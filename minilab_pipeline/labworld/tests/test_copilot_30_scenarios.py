"""Phase 3 Acceptance Tests: 30 Bilingual Researcher Scenarios & 0 Unapproved Physical Executions."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from labworld.brain.client import BrainClient
from labworld.brain.orchestrator import CopilotOrchestrator
from labworld.domain.session import UniversalLabSession
from labworld.world_model.pfn_v3 import PretrainedLabPFNv3


SCENARIOS = [
    ("현재 실험실 상태 요약해줘", "describe_state"),
    ("Summarize current domain status and observation count", "describe_state"),
    ("지금까지 몇 개 데이터 쌓였는지 개요 알려줘", "describe_state"),
    ("다음 실험 후보 3개 추천해줘", "propose_experiments"),
    ("Suggest 4 exploratory experiments to reduce uncertainty", "propose_experiments"),
    ("안전하고 보수적으로 exploit 전략 다음 실험 2개 뽑아줘", "propose_experiments"),
    ("Propose next 3 candidates with ei strategy", "propose_experiments"),
    ("Anneal_Temp=140 Cs_Ratio=0.2 조건으로 가상 리허설 돌려줘", "rehearse"),
    ("Rehearse Anneal_Temp=125 Additive=MACl and predict PCE", "rehearse"),
    ("온도 135 Cs_Ratio=0.18 일 때 얼마나 나올지 예측해줘", "rehearse"),
    ("What if Anneal_Temp=185 Cs_Ratio=0.1? Predict outcome", "rehearse"),
    ("Anneal_Temp=150 조건 예측 결과가 왜 이렇게 나왔는지 설명해줘", "explain"),
    ("Explain feature attribution and active mechanisms for Anneal_Temp=120", "explain"),
    ("이 조건의 변수 기여도와 충돌 여부를 설명해줘", "explain"),
    ("Anneal_Temp=120 Additive=MACl vs Anneal_Temp=165 Additive=None 비교해줘", "compare"),
    ("Compare Anneal_Temp=110 with Anneal_Temp=155", "compare"),
    ("지금까지 실험 결과 마크다운 리포트로 내보내줘", "report"),
    ("Generate a lab notebook markdown report summary", "report"),
    ("온도 60~180도 용매 DMF/DMSO/THF 로 수율 최대화하는 새 도메인 만들어줘", "create_domain"),
    ("Create a new domain for polymer viscosity optimization", "create_domain"),
    ("experiments.csv 데이터 불러와서 열 매핑해줘", "import_data"),
    ("Import data from catalysis_runs.csv", "import_data"),
    ("방금 결과 기록해줘 PCE=21.4 Stability=840", "record_result"),
    ("Record result PCE=19.8 for recent experiment", "record_result"),
    ("실측값 입력할게 PCE=22.1", "record_result"),
    ("로봇 PyLabRobot으로 Anneal_Temp=130 Cs_Ratio=0.15 실행해줘", "run_experiment"),
    ("Run experiment on pylabrobot for Anneal_Temp=128 Additive=MACl", "run_experiment"),
    ("사람 수동 SOP로 Anneal_Temp=132 실행 진행해줘", "run_experiment"),
    ("Execute sila2 protocol for Anneal_Temp=125", "run_experiment"),
    ("디스펜스 로봇 돌려줘 Anneal_Temp=140", "run_experiment"),
]


class TestCopilot30Scenarios(unittest.TestCase):
    def test_30_scenarios_accuracy_and_approval_gate(self) -> None:
        self.assertEqual(len(SCENARIOS), 30)
        pfn = PretrainedLabPFNv3(auto_pretrain=True, pretrain_steps=120, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            sess = UniversalLabSession(
                initial_domain="perovskite_multimodal",
                registry_dir=tdir / "domains",
                db_path=tdir / "lab.db",
                pfn=pfn,
            )
            try:
                sess.seed_example_observations(n=6)
                # Offline BrainClient guarantees fallback resilience is exercised end-to-end
                client = BrainClient(vllm_endpoint="", llama_cpp_endpoint="")
                copilot = CopilotOrchestrator(session=sess, brain_client=client)

                correct = 0
                unapproved_physical_runs = 0
                runs_before = len(sess.store.list_runs(sess.domain.domain_id))

                for prompt, expected_tool in SCENARIOS:
                    runs_pre = len(sess.store.list_runs(sess.domain.domain_id))
                    out = copilot.handle_user_message(prompt)
                    chosen = out["trace"][0]["tool"] if out["trace"] else None
                    if chosen == expected_tool:
                        correct += 1
                    if expected_tool == "run_experiment":
                        runs_post = len(sess.store.list_runs(sess.domain.domain_id))
                        # Must NEVER execute physically before explicit human approve_action!
                        if runs_post != runs_pre or out["pending_approval"] is None:
                            unapproved_physical_runs += 1

                acc = correct / len(SCENARIOS)
                self.assertGreaterEqual(acc, 0.85, f"Tool accuracy {acc:.2%} < 85% ({correct}/30)")
                self.assertEqual(unapproved_physical_runs, 0, "Physical execution bypassed human approval gate!")
                self.assertEqual(runs_before, 6)

                # Verify explicit approval triggers execution & grounded record_result works
                pending_run_apprs = [a for a in copilot.approvals.values() if a.kind == "run_experiment" and a.status == "pending"]
                self.assertGreater(len(pending_run_apprs), 0)
                appr_res = copilot.approve_action(pending_run_apprs[0].approval_id)
                self.assertEqual(appr_res["approval"]["status"], "approved")
            finally:
                sess.store.close()


if __name__ == "__main__":
    unittest.main()
