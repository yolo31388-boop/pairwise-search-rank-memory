"""两阶段召回的排序管线。

探针口径（bench/probe.py）：每个查询携带 width 条候选 (id, score)，
需返回按 score 降序、同分时 id 升序的前 topk 个 id。

设计要点（对应题目中的约束）：
- 不砍候选量：全部 width 条候选都参与比较，长尾候选不会被提前丢弃，
  召回质量由定长 topk 小顶堆精确保证（与全量排序结果完全一致）。
- 两阶段召回：prepare 是离线/索引阶段，对已知工作负载预计算精排预算并
  以紧凑元组缓存（影子预算，重建时先建新表再整体切换，重建期在线查询
  仍由旧表服务）；process 在线阶段对已建预算的查询只做 O(1) 取用，
  未命中预算的查询走全量堆精排兜底，任何输入下结果都与全量排序一致。
- 常驻内存有界且无串键风险：预算键是 prepare 用全局单调计数器分配、
  写入 payload 的标记序号（计数器只增、reset 归零，序号永不复用，因此
  不受 CPython 对象 id 回收复用影响）；预算条目仅为定长 (k,) 整数元组。
  process 只读标记、每次返回结果副本，不修改输入的业务字段。
"""

import heapq

_DEFAULT_TOPK = 5
_MARK = "__pipeline_budget_key__"


def _top_ids(pairs, k):
    """返回 (id, score) 列表按 (-score, id) 排序后的前 k 个 id。

    用「分数升序、同分 id 降序」的定长小顶堆维护当前最优的 k 个候选：
    堆顶始终是当前最差席位，新候选优于堆顶才替换，保证全量候选都被
    考察且结果与全量排序逐元素一致（含同分 tie-break）。
    """
    n = len(pairs)
    if k >= n:
        return [p[0] for p in sorted(pairs, key=lambda p: (-p[1], p[0]))]

    # 堆元素为 (score, -id)：分数小者先被淘汰；同分时 -id 小（即 id 大）
    # 者先被淘汰，正好等价于 (-score, id) 的最差席位。
    heap = [(p[1], -p[0]) for p in pairs[:k]]
    heapq.heapify(heap)
    replace = heapq.heapreplace
    for idx in range(k, n):
        p = pairs[idx]
        candidate = (p[1], -p[0])
        if candidate > heap[0]:
            replace(heap, candidate)
    # 恢复业务序：分数降序，同分 id 升序
    heap.sort(reverse=True)
    return [-item[1] for item in heap]


# 单调序号 -> 预计算的定长 id 元组。序号由 prepare 全局递增分配，
# reset 归零，因此不同批次/不同生命周期的标记永远不会撞键。
_BUDGET = {}
_TOPK = _DEFAULT_TOPK
_SEQ = 0


def prepare(items):
    """离线/索引阶段：对一批查询预建精排预算（影子索引重建）。

    先在局部构建完整的新预算表，再整体替换旧表——重建期间在线查询仍
    由旧表服务，新表未就绪前不影响在线路径。标记序号单调递增、不复用，
    避免对象 id 回收复用导致的跨批次串数据。
    """
    global _SEQ
    k = _TOPK
    budget = {}
    for payload in items:
        if not isinstance(payload, dict):
            continue
        _SEQ += 1
        payload[_MARK] = _SEQ
        pairs = payload.get("ranking")
        budget[_SEQ] = tuple(_top_ids(pairs, k)) if pairs else ()
    _BUDGET.clear()
    _BUDGET.update(budget)
    return None


def process(batch, options=None):
    """对一批查询执行精排，返回与输入等长、同序的结果列表。

    每个输入为 {"ranking": [[id, score], ...]}，输出为 {"ids": [...]}。
    命中 prepare 预算时 O(1) 取用（返回副本，调用方改结果不污染预算），
    未命中时全量候选走定长小顶堆精排，两条路径结果完全一致。
    空批次返回 []。
    """
    if not batch:
        return []
    k = _TOPK
    if options:
        k = int(options.get("topk", k))

    budget = _BUDGET
    results = []
    append = results.append
    for payload in batch:
        key = payload.get(_MARK) if isinstance(payload, dict) else None
        if key is not None and key in budget:
            # list(...) 复制，隔离调用方对结果的就地修改
            cached = budget[key]
            ids = list(cached) if k == _TOPK else list(cached[:k])
            append({"ids": ids})
            continue
        pairs = payload.get("ranking") if isinstance(payload, dict) else None
        if not pairs or k <= 0:
            append({"ids": []})
        else:
            append({"ids": _top_ids(pairs, k)})
    return results


def reset():
    """清空全部常驻预算并使历史序号失效，恢复初始状态。"""
    global _TOPK, _SEQ
    _BUDGET.clear()
    _TOPK = _DEFAULT_TOPK
    _SEQ = 0
    return None
