# -*- coding: utf-8 -*-
"""
Main Entry
==========================================
Large Model-Driven Functional Training System for Basketball and Athletics
For Obesity-Specific Intelligent Training (OSITS)

Corresponding paper:
    "The Model of a Large Model-Driven Functional Training System for
     Basketball and Athletics For Obesity-Specific Intelligent Training"

Usage:
    # End-to-end run (data -> knowledge graph -> decision engine ->
    # statistical analysis -> figures -> report)
    python main.py all

    # Data preprocessing only
    python main.py preprocess

    # Knowledge graph summary
    python main.py kg

    # Run the decision engine for a single athlete and output a prescription
    python main.py decide --id 1 --week 3 --session 1

    # Statistical analysis + visualization
    python main.py analyze
"""

from __future__ import annotations

import argparse
import sys

from utils import get_logger, set_seed

logger = get_logger("osits.main")


def cmd_preprocess(args) -> None:
    """Data preprocessing."""
    from data_preprocess.preprocess import run_preprocess
    dfs = run_preprocess()
    print(f"\n[Preprocessing complete] Participants: {len(dfs['baseline'])}")
    print(f"  Daily sessions: {len(dfs['daily'])}")
    print(f"  Weekly data: {len(dfs['weekly'])}")
    print(f"  Post-test data: {len(dfs['posttest'])}")


def cmd_kg(args) -> None:
    """Knowledge graph summary and rule library."""
    from knowledge_graph.kg_builder import KnowledgeGraph
    from knowledge_graph.rules import EXERCISE_LIBRARY, rule_summary
    kg = KnowledgeGraph(embed_dim=32, epochs=100)
    print(f"\n[Knowledge Graph] {len(kg.triples)} triples, "
          f"{len(kg.entities)} entities, {len(kg.relations)} relations")
    print(f"[Exercise Library] {len(EXERCISE_LIBRARY)} exercises")
    print("\n[Safety Rule Library]")
    print(rule_summary())


def cmd_decide(args) -> None:
    """Run the decision engine for a single athlete."""
    from data_preprocess.preprocess import participant_state_lookup, run_preprocess
    from knowledge_graph.kg_builder import KnowledgeGraph
    from models.decision_engine import DecisionEngine
    from models.rag import RAGRetriever

    dfs = run_preprocess()
    kg = KnowledgeGraph(embed_dim=32, epochs=100)
    retriever = RAGRetriever(kg)
    engine = DecisionEngine(kg, retriever, backend=args.backend)

    state = participant_state_lookup(dfs, args.id, args.week, args.session)
    decision = engine.decide(state, acwr=args.acwr)
    print("\n" + "=" * 60)
    print(f"Athlete #{args.id} | Week {args.week} Session {args.session}")
    print(f"BMI={state['bmi']}, HRV ratio={state.get('hrv_ratio', '?')}, "
          f"knee valgus={state.get('knee_valgus_deg', '?')} deg, "
          f"RPE={state.get('rpe', '?')}")
    print(f"Traffic light: {decision['light_state']} | "
          f"Uncertainty: {decision['uncertainty']} | "
          f"HITL: {decision['human_in_the_loop']}")
    if decision["rule_hits"]:
        print("\n[Knowledge Graph Rule Hits]")
        for r in decision["rule_hits"]:
            print(f"  - [{r['rule_id']}] {r['description']}")
    print("\n[Retrieved Evidence]")
    for e in decision["evidence"][:5]:
        print(f"  ({e['head']}) -[{e['relation']}]-> ({e['tail']})")
    print("\n[Generated Prescription]")
    print(decision["prescription_text"])


def cmd_analyze(args) -> None:
    """Statistical analysis + visualization."""
    from analysis.statistics import compare_groups
    from analysis.visualization import generate_all_figures
    from data_preprocess.preprocess import run_preprocess

    dfs = run_preprocess()
    posttest = dfs["posttest"]
    weekly = dfs["weekly"]

    metrics = ["fms_post", "ybt_post", "sprint34_s", "jump_shot_accuracy_pct",
               "sprint30_s", "triple_jump_m", "adherence_pct"]
    print(f"\n{'Metric':<24}{'EG':<12}{'CG':<12}{'t':<8}{'p':<8}{'g':<8}")
    print("-" * 72)
    for m in metrics:
        r = compare_groups(posttest, m, "group")
        print(f"{m:<24}{r['eg_mean']:.2f}+/-{r['eg_sd']:.2f}  "
              f"{r['cg_mean']:.2f}+/-{r['cg_sd']:.2f}  "
              f"{r['t']:.3f}   {r['p_value']:.4f}  {r['hedges_g']:.3f}")

    print("\n[Generating figures]")
    paths = generate_all_figures(dfs["baseline"], weekly, posttest, dfs["daily"])
    for name, p in paths.items():
        if p:
            print(f"  {name}: {p}")


def cmd_all(args) -> None:
    """End-to-end full run."""
    from experiments.run_analysis import run_full_experiment
    results = run_full_experiment(seed=args.seed)
    print("\n" + "=" * 60)
    print("[End-to-end experiment complete]")
    print(f"  KG: {results['kg']['triples']} triples")
    print(f"  Decisions: {results['decision_engine']['n_decisions']}")
    print(f"  Traffic lights: {results['decision_engine']['light_distribution']}")
    print(f"  Injury Log-rank p = {results['injury_logrank']['p_value']:.4f}")
    print("  Report: output/reports/experiment_report.md")
    print("  Figures: output/figures/")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="osits",
        description="Large Model-Driven Functional Training System for "
                    "Obesity-Specific Intelligent Training (OSITS)")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("preprocess", help="data preprocessing")
    sub.add_parser("kg", help="knowledge graph summary")

    p_decide = sub.add_parser("decide", help="single-athlete decision")
    p_decide.add_argument("--id", type=int, default=1, help="participant ID")
    p_decide.add_argument("--week", type=int, default=1, help="week")
    p_decide.add_argument("--session", type=int, default=1, help="session number")
    p_decide.add_argument("--acwr", type=float, default=1.0, help="ACWR value")
    p_decide.add_argument("--backend", type=str, default="rule",
                          choices=["rule", "mock", "openai"], help="LLM backend")

    sub.add_parser("analyze", help="statistical analysis + visualization")
    sub.add_parser("all", help="end-to-end full run")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    set_seed(args.seed)
    commands = {
        "preprocess": cmd_preprocess,
        "kg": cmd_kg,
        "decide": cmd_decide,
        "analyze": cmd_analyze,
        "all": cmd_all,
    }
    try:
        commands[args.command](args)
    except KeyboardInterrupt:
        logger.warning("Interrupted by user")
        return 130
    except Exception as e:
        logger.exception("Execution failed: %s", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
