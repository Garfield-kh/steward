"""Each inference uses a fresh temporary directory. Only selected public data is supplied."""

from functools import partial
from itertools import count
import os

from link96 import ROOT, STATE, load, save
import time
from actors96 import core_enabled, evolve, review, lite_enabled, subtraction
from baseline96 import load_baseline, policysha
from promotion96 import review_catalog
import hashlib

if not __debug__:
    raise RuntimeError("RSI integrity checks require Python without -O")
CAT = ROOT / "public_catalog.json"
assert (
    hashlib.sha256(CAT.read_bytes()).hexdigest()
    == "d1d1795cfb0ba03f659670459e5bbb3f833fc599a072dba82040073304cc70f9"
)
public = load(CAT)
base = load_baseline()


def note(n, stage, complete=False):
    path = STATE / "progress.json"
    old = load(path) if path.exists() else {}
    if old.get("stage") != stage or bool(old.get("complete")) != complete:
        print(time.strftime("%H:%M:%S"), stage, flush=True)
        save(
            path,
            dict(
                round=n,
                stage=stage,
                complete=complete,
                events=(old.get("events", []) + [time.strftime("%H:%M:%S") + " " + stage])[-32:],
            ),
        )


def path(n, name):
    return STATE / f"r{n:02d}-{name}.json"


def model(n, kind, fn, inputs, history):
    f = path(n, kind)
    if f.exists():
        return load(f)
    feedback = list(history)
    for attempt in range(3):
        try:
            result = fn(*inputs, feedback)
            return save(f, result)
        except (ValueError, RuntimeError, SyntaxError) as exc:
            print(type(exc).__name__, str(exc)[:180], flush=True)
            if attempt == 2:
                raise
            feedback.append(dict(format_error=str(exc)[:160], requirement="请按输出格式和可用的接口重做。"))
            time.sleep(3)


def _effective(policy):
    """The optional directive consumes exactly one line, even with an empty body."""
    from lite_policy import split_guidance

    omitted, text = split_guidance(policy["guidance"])
    effective = omitted, text, policy["helpers"], policy["guards"]
    if "robot" in policy:
        return (*effective, policy["core"], policy["robot"])
    return (*effective, policy["core"]) if core_enabled() else effective


def _direction(evidence, candidate, assessment, history):
    """A rejected idea and the decision to leave the research question are separate."""
    import actors96
    from research_policy import compact

    schema = actors96._obj(decision=dict(type="string", enum=["revise", "next_round"]),
                           evidence=actors96._TEXT, reason=actors96._TEXT, next_question=actors96._TEXT)
    task = """You are Evolver. A proposal was returned for revision. You now prefer to keep
the parent or roll back this idea. You control whether to continue researching this SAME
round. The default is revise. Prefer to investigate another hypothesis on these same targets,
run a counterexample or simplify further. Choose next_round only if you independently decide
this question should be closed. Cite actual evidence, explain why, and identify a next question.
Time spent, rewrite count, an unknown check or a request for revision never force advancement.
You cannot approve a proposal, schedule a trial, or change promotion rules here."""
    review = next((item["verifier"] for item in reversed(history) if "verifier" in item), {})
    data = compact(dict(evidence=evidence, action=candidate["operation"], rationale=candidate["rationale"],
                        verifier=review, assessment=assessment))
    result = actors96._ask("evolver-direction", task, data, schema, None)
    if result.get("decision") not in ("revise", "next_round") or any(
            not result.get(k,"").strip() for k in ("evidence","reason","next_question")):
        raise ValueError("Explicit Evolver decision and evidence required")
    return result


def propose(n, parent, history, targets, baseline):
    """A returned research draft stays on the same public question until resolved."""
    evidence = load(path(n, "evidence"))
    catalog = review_catalog(public, targets, baseline)
    feedback = list(history)
    previous = parent
    reviewer = partial(review, round_parent=parent) if core_enabled() else review
    research = "robot" in base
    prior_review = None
    for attempt in count():
        prefix = "" if not attempt else ("rewrite-" if attempt == 1 else f"rewrite-{attempt:02d}-")
        if research and attempt:
            ceiling = os.getenv("RSI_RESEARCH_REVISIONS")
            if ceiling and attempt > int(ceiling) and not path(n, prefix+"proposal").exists():
                note(n, f"第 {n} 轮 · 退修预算已用完，保留本轮断点")
                raise RuntimeError("Same-round revision paused. Raise RSI_RESEARCH_REVISIONS to resume.")
        proposer = evolve
        verifier_context = feedback
        if lite_enabled():
            audit_context = feedback
            if "robot" in base:
                from research_session import Lab
                lab = Lab(n, attempt, previous, parent, base, evidence, catalog, feedback)
                phase = f"第 {attempt} 次改稿" if attempt else "首稿"
                note(n, f"第 {n} 轮 · Evolver {phase}调查源码与公开轨迹")
                lab.investigate()
                current = dict(investigation=lab.context())
                audit_context = feedback + [dict(current, previous_investigation=lab.inherited)]
                feedback = feedback + [current]
            stage = "独立审查原生函数，再审查策略层" if core_enabled() else "独立减法审查"
            note(n, f"第 {n} 轮 · Evolver " + ("改稿前" if attempt else "提案前") + stage)
            assessment = model(
                n, prefix + "subtraction", subtraction, (evidence, previous, base, parent), audit_context
            )
            proposer = partial(evolve, assessment=assessment, frozen=base, round_parent=parent)
            if "robot" in base:
                proposer = partial(lab.develop, assessment=assessment)
            verifier_context = feedback + [dict(subtraction=assessment, edit_parent=previous)]
        note(n, f"第 {n} 轮 · Evolver " + ("按泛化建议改稿" if attempt else "生成草稿"))
        candidate = model(n, prefix + "proposal", proposer, (evidence, previous), feedback)
        if lite_enabled():
            # A directive with and without a terminal newline can have identical effect.
            effective = _effective(candidate)
            if effective in (_effective(parent), _effective(base)):
                retain = effective == _effective(parent)
                checked = dict(
                    decision="keep" if retain else "rollback",
                    checks=[],
                    source="controller",
                    subtraction=assessment,
                    feedback="保留本轮父版，不重复试验" if retain else "恢复冻结基线，不重复试验",
                )
                restored = dict(candidate, **(parent if retain else base))
                if research and attempt:
                    note(n, f"第 {n} 轮 · Evolver 决定继续本轮研究或转入下一轮")
                    direction = model(n, prefix+"direction", _direction,
                                      (evidence, candidate, assessment), feedback)
                    checked["evolver_direction"] = direction
                    if direction["decision"] == "revise":
                        checked.update(decision="revise", feedback=direction["reason"])
                        save(path(n, prefix+"review"), checked)
                        previous = {k: restored[k] for k in base}
                        feedback = [*history, dict(verifier=prior_review,
                            instruction=direction["next_question"], direction=direction)]
                        continue
                    checked["feedback"] = direction["reason"]
                return restored, save(path(n, prefix + "review"), checked)
        note(n, f"第 {n} 轮 · Verifier 审核抽象程度、迁移范围与验证方案")
        checked = model(
            n, prefix + "review", reviewer, (evidence, base, candidate, catalog), verifier_context
        )
        if not core_enabled() and policysha(candidate) == policysha(base):
            checked = dict(
                checked, decision="revise", checks=[], feedback="候选与冻结基线相同，请修改决策规则"
            )
        if research:
            if checked["decision"] == "trial":
                break
            if checked["decision"] not in ("revise","reject"):
                raise ValueError("Unexpected review cannot advance a research round")
            prior_review = checked
            # Do not inherit code that failed a hard rejection. Keep critique and
            # experimental records; a corrected proposal always needs fresh review.
            previous = parent if checked["decision"] == "reject" else {k:candidate[k] for k in base}
            feedback = [*history, dict(verifier=checked, draft=candidate,
                instruction="继续研究本轮原问题，优先修复反例。可以换假设。保留父版或回滚后，由你明确决定是否进入下一轮。")]
            continue
        if checked["decision"] != "revise" or attempt == 1:
            break
        instruction = (
            "先复查原生函数，允许换方向。相对本轮父版只改一处，不叠加已退回的改动。"
            if core_enabled()
            else "落实 coaching 后重新提交同一能力"
        )
        feedback.append(dict(draft=candidate, verifier=checked, instruction=instruction))
        previous = {k: candidate[k] for k in base}
    return candidate, checked
