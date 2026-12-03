"""Replication Gate & Structural Revision Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from models.base_physics import BasePhysicsModel
from models.world_model import VirtualLabWorldModel
from .evidence import EvidenceSnapshot, SequentialEvidenceTracker
from .llm_hypothesis import LLMHypothesisGenerator, ProposedHypothesis


@dataclass(frozen=True)
class RevisionEvent:
    """Structured audit record of alarms, replication decisions, and structural revisions."""

    session_id: int
    event_type: str  # ALARM | REPLICATION_CONFIRMED | REPLICATION_DISMISSED | REPLICATION_TIEBREAKER | STRUCTURAL_REVISION | GRAMMAR_EXHAUSTED
    stage_j: int
    suspect_x: np.ndarray | None = None
    suspect_orig_residual: float | None = None
    replicate_residuals: tuple[float, ...] = ()
    selected_edit: str | None = None
    bic_improvement: float | None = None
    e_value: float | None = None
    threshold: float | None = None
    proposed_hypotheses: tuple[dict[str, str], ...] = ()
    edit_rationale: str | None = None


@dataclass
class _PendingReplicationState:
    suspect_x: np.ndarray
    suspect_orig_residual: float
    suspect_global_idx: int
    suspect_win_idx: int
    collected_y_corr: list[float] = field(default_factory=list)
    collected_global_indices: list[int] = field(default_factory=list)
    tiebreaker_requested: bool = False


class RevisionGate:
    """Two-stage Evolution & Defense Engine: Sequential Alarm -> Replication Gate -> Structural Revision."""

    def __init__(
        self,
        n_replicates: int = 2,
        replicate_residual_threshold: float = 0.25,
        replicate_disagreement_sigma: float = 4.0,
        obs_noise_std: float = 0.08,
        bic_min_improvement: float = 2.0,
        use_replication_gate: bool = True,
        use_structural_revision: bool = True,
        hypothesis_generator: LLMHypothesisGenerator | None = None,
    ) -> None:
        self.n_replicates = int(n_replicates)
        self.replicate_residual_threshold = float(replicate_residual_threshold)
        self.replicate_disagreement_sigma = float(replicate_disagreement_sigma)
        self.obs_noise_std = float(obs_noise_std)
        self.bic_min_improvement = float(bic_min_improvement)
        self.use_replication_gate = bool(use_replication_gate)
        self.use_structural_revision = bool(use_structural_revision)
        self.hypothesis_generator = hypothesis_generator

        self.state: str = "MONITORING"  # "MONITORING" | "PENDING_REPLICATION"
        self._pending: _PendingReplicationState | None = None
        self.events: list[RevisionEvent] = []

    def pending_replicate_requests(self) -> list[np.ndarray]:
        """Return forced replicate points for the upcoming batch if waiting on replication."""
        if self.state != "PENDING_REPLICATION" or self._pending is None:
            return []
        if self._pending.tiebreaker_requested:
            return [self._pending.suspect_x.copy()]
        return [self._pending.suspect_x.copy() for _ in range(self.n_replicates)]

    def _attempt_structural_revision(
        self,
        session_id: int,
        world_model: VirtualLabWorldModel,
        evidence_tracker: SequentialEvidenceTracker,
        snapshot: EvidenceSnapshot,
    ) -> None:
        """Score available structural edits by BIC and upgrade BasePhysicsModel if warranted."""
        if not self.use_structural_revision:
            return

        X_act, y_act = world_model.active_data()
        avail_edits = world_model.base_model.available_edits()
        if not avail_edits or len(y_act) < 6:
            self.events.append(
                RevisionEvent(
                    session_id=session_id,
                    event_type="GRAMMAR_EXHAUSTED",
                    stage_j=evidence_tracker.stage_j,
                    e_value=snapshot.e_value,
                    threshold=snapshot.threshold,
                )
            )
            evidence_tracker.reset_window()
            return

        like = evidence_tracker.likelihood
        df = evidence_tracker.evidence_df
        scale = evidence_tracker.evidence_scale

        m_curr = world_model.base_model.clone()
        m_curr.fit(X_act, y_act, likelihood=like)
        curr_bic = m_curr.bic(X_act, y_act, df=df, scale=scale, likelihood=like)

        proposed_list: list[ProposedHypothesis] = []
        dynamic_map: dict[str, ProposedHypothesis] = {}
        if self.hypothesis_generator is not None:
            proposed_list = self.hypothesis_generator.propose_candidates(X_act, y_act, m_curr)
            for prop in proposed_list:
                try:
                    m_curr.register_dynamic_edit(
                        name=prop.name,
                        expr=prop.expr,
                        description=prop.description,
                    )
                    dynamic_map[prop.name] = prop
                except ValueError:
                    continue
            avail_edits = m_curr.available_edits()

        best_edit: str | None = None
        best_bic = curr_bic
        for edit_name in avail_edits:
            m_cand = m_curr.clone_with_edit(edit_name)
            m_cand.fit(X_act, y_act, likelihood=like)
            cand_bic = m_cand.bic(X_act, y_act, df=df, scale=scale, likelihood=like)
            if cand_bic > best_bic:
                best_bic = cand_bic
                best_edit = edit_name

        proposed_records = tuple(
            {
                "name": p.name,
                "expr": p.expr,
                "rationale": p.rationale,
                "source": p.source,
            }
            for p in proposed_list
        )

        bic_gain = best_bic - curr_bic
        if best_edit is not None and bic_gain >= self.bic_min_improvement:
            if best_edit in dynamic_map:
                prop = dynamic_map[best_edit]
                world_model.base_model.register_dynamic_edit(
                    name=prop.name,
                    expr=prop.expr,
                    description=prop.description,
                )
                rationale = f"[{prop.source}] {prop.rationale} (수식: {prop.expr})"
            else:
                spec_desc = world_model.base_model.all_edit_specs()[best_edit].description
                rationale = f"기본 편집 문법 채택: {spec_desc}"

            world_model.revise_structure(best_edit)
            stage_before = evidence_tracker.stage_j
            evidence_tracker.advance_stage()
            self.events.append(
                RevisionEvent(
                    session_id=session_id,
                    event_type="STRUCTURAL_REVISION",
                    stage_j=stage_before,
                    selected_edit=best_edit,
                    bic_improvement=float(bic_gain),
                    e_value=snapshot.e_value,
                    threshold=snapshot.threshold,
                    proposed_hypotheses=proposed_records,
                    edit_rationale=rationale,
                )
            )
        else:
            self.events.append(
                RevisionEvent(
                    session_id=session_id,
                    event_type="GRAMMAR_EXHAUSTED",
                    stage_j=evidence_tracker.stage_j,
                    selected_edit=best_edit,
                    bic_improvement=float(bic_gain),
                    e_value=snapshot.e_value,
                    threshold=snapshot.threshold,
                    proposed_hypotheses=proposed_records,
                )
            )
            evidence_tracker.reset_window()

    def _reference_null_prediction(
        self,
        world_model: VirtualLabWorldModel,
        x_suspect: np.ndarray,
        exclude_global_indices: Sequence[int],
    ) -> float:
        """Predict at x_suspect using current model class MLE fitted excluding the replicates."""
        excl = set(exclude_global_indices)
        keep_X = []
        keep_y = []
        for idx, (x_row, y_val, act) in enumerate(
            zip(world_model._X_list, world_model._y_corr, world_model._active_mask)
        ):
            if act and idx not in excl:
                keep_X.append(x_row)
                keep_y.append(y_val)

        if len(keep_y) < world_model.base_model.param_count:
            return float(world_model.base_model.predict(x_suspect[None, :])[0])

        m_ref = world_model.base_model.clone()
        m_ref.fit(np.vstack(keep_X), np.asarray(keep_y, dtype=float), likelihood=world_model.likelihood)
        return float(m_ref.predict(x_suspect[None, :])[0])

    def process_round(
        self,
        session_id: int,
        world_model: VirtualLabWorldModel,
        evidence_tracker: SequentialEvidenceTracker,
        snapshot: EvidenceSnapshot,
        replicate_y_corr: Sequence[float] = (),
        replicate_global_indices: Sequence[int] = (),
    ) -> list[np.ndarray]:
        """Advance the Replication Gate state machine; return any new pending replicate points."""
        if not self.use_structural_revision:
            return []

        if self.state == "PENDING_REPLICATION" and self._pending is not None:
            pend = self._pending
            pend.collected_y_corr.extend(float(v) for v in replicate_y_corr)
            pend.collected_global_indices.extend(int(i) for i in replicate_global_indices)

            ref_pred = self._reference_null_prediction(
                world_model,
                pend.suspect_x,
                exclude_global_indices=pend.collected_global_indices,
            )
            rep_residuals = [y_c - ref_pred for y_c in pend.collected_y_corr]

            # Check if 2 replicates strongly disagree (e.g. one replicate hit an outlier)
            if (
                len(rep_residuals) == 2
                and not pend.tiebreaker_requested
                and abs(rep_residuals[0] - rep_residuals[1])
                > self.replicate_disagreement_sigma * self.obs_noise_std
            ):
                pend.tiebreaker_requested = True
                self.events.append(
                    RevisionEvent(
                        session_id=session_id,
                        event_type="REPLICATION_TIEBREAKER",
                        stage_j=evidence_tracker.stage_j,
                        suspect_x=pend.suspect_x.copy(),
                        suspect_orig_residual=pend.suspect_orig_residual,
                        replicate_residuals=tuple(float(r) for r in rep_residuals),
                    )
                )
                return [pend.suspect_x.copy()]

            # Confirm if (a) majority matches orig_sign & threshold OR
            # (b) >=2 replicates tightly agree with same non-zero sign & >= threshold
            orig_sign = 1.0 if pend.suspect_orig_residual >= 0.0 else -1.0
            confirm_votes = sum(
                1
                for r in rep_residuals
                if (r * orig_sign > 0.0) and abs(r) >= self.replicate_residual_threshold
            )
            needed = (len(rep_residuals) // 2) + 1
            tight_agree = (
                len(rep_residuals) >= 2
                and (max(rep_residuals) - min(rep_residuals))
                <= self.replicate_disagreement_sigma * self.obs_noise_std
                and all(abs(r) >= self.replicate_residual_threshold for r in rep_residuals)
                and (all(r > 0.0 for r in rep_residuals) or all(r < 0.0 for r in rep_residuals))
            )
            confirmed = (confirm_votes >= needed) or tight_agree

            if confirmed:
                self.events.append(
                    RevisionEvent(
                        session_id=session_id,
                        event_type="REPLICATION_CONFIRMED",
                        stage_j=evidence_tracker.stage_j,
                        suspect_x=pend.suspect_x.copy(),
                        suspect_orig_residual=pend.suspect_orig_residual,
                        replicate_residuals=tuple(float(r) for r in rep_residuals),
                        e_value=snapshot.e_value,
                        threshold=snapshot.threshold,
                    )
                )
                self.state = "MONITORING"
                self._pending = None
                self._attempt_structural_revision(
                    session_id, world_model, evidence_tracker, snapshot
                )
            else:
                # One-time outlier: dismiss suspect observation and keep current model class
                world_model.mark_dismissed_outlier(pend.suspect_global_idx)
                evidence_tracker.dismiss_window_point(
                    pend.suspect_win_idx, world_model.base_model
                )
                self.events.append(
                    RevisionEvent(
                        session_id=session_id,
                        event_type="REPLICATION_DISMISSED",
                        stage_j=evidence_tracker.stage_j,
                        suspect_x=pend.suspect_x.copy(),
                        suspect_orig_residual=pend.suspect_orig_residual,
                        replicate_residuals=tuple(float(r) for r in rep_residuals),
                        e_value=snapshot.e_value,
                        threshold=snapshot.threshold,
                    )
                )
                self.state = "MONITORING"
                self._pending = None
            return []

        # State == MONITORING: check for sequential evidence alarm
        if snapshot.alarm_triggered and snapshot.n_window >= evidence_tracker.min_obs_before_alarm:
            # Score suffix points using full-history reference residuals x positive log-ratio
            X_act, y_act = world_model.active_data()
            if len(y_act) >= world_model.base_model.param_count:
                m_ref = world_model.base_model.clone()
                m_ref.fit(X_act, y_act, likelihood=world_model.likelihood)
            else:
                m_ref = world_model.base_model

            X_suf = np.vstack([world_model._X_list[i] for i in snapshot.active_global_indices])
            y_suf = np.asarray(
                [world_model._y_corr[i] for i in snapshot.active_global_indices],
                dtype=float,
            )
            ref_res_all = y_suf - m_ref.predict(X_suf)
            priority = np.maximum(snapshot.point_log_ratios, 0.0) * np.minimum(
                np.abs(ref_res_all), 1.5
            )
            if float(np.max(priority)) > 0.0:
                best_pos = int(np.argmax(priority))
            else:
                best_pos = int(np.argmax(np.abs(ref_res_all)))

            win_idx = int(snapshot.active_win_indices[best_pos])
            global_idx = int(snapshot.active_global_indices[best_pos])
            suspect_x = world_model._X_list[global_idx].copy()
            suspect_res = float(ref_res_all[best_pos])

            self.events.append(
                RevisionEvent(
                    session_id=session_id,
                    event_type="ALARM",
                    stage_j=evidence_tracker.stage_j,
                    suspect_x=suspect_x.copy(),
                    suspect_orig_residual=suspect_res,
                    e_value=snapshot.e_value,
                    threshold=snapshot.threshold,
                )
            )

            if not self.use_replication_gate:
                self._attempt_structural_revision(
                    session_id, world_model, evidence_tracker, snapshot
                )
                return []

            self._pending = _PendingReplicationState(
                suspect_x=suspect_x,
                suspect_orig_residual=suspect_res,
                suspect_global_idx=global_idx,
                suspect_win_idx=win_idx,
            )
            self.state = "PENDING_REPLICATION"
            return self.pending_replicate_requests()

        return []
