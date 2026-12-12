"""Per-student online expansion for the ``_incorub`` experiment."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from ..data.dataset import testcase_rubric_mask
from ..data.incremental import discover_rows, rubric_view
from ..model.baselines.bkt import BayesianKnowledgeTracing
from ..model.baselines.dbkt import DynamicBayesianKnowledgeTracing, _as_qmatrix
from ..model.baselines.irt import ItemResponseTheory
from ..model.dbn import LIBKTModel
from ..model.emission import EmissionModel
from .em_evaluator_code import save_evaluation_inputs
from .em_evaluator_v2 import LIBKTEMEvaluator
from .metrics import (
    compute_metrics,
    compute_solution_balanced_accuracy,
    compute_testcase_metrics,
)
from .mle_evaluator import MLEEvaluator


@torch.no_grad()
def solution_records(probabilities, batch, time_step, available, rationality):
    """Score true questions while restricting candidates to already visible rubrics."""
    # (particles, full rubric layout); deterministic baselines have one particle.
    questions = batch["rubric_question_indices"][0].to(probabilities.device)
    solutions = batch["rubric_solution_indices"][0].to(probabilities.device)
    chosen = batch["solution_indices"][0, time_step].to(probabilities.device)
    observed = ~batch["mask"][0, time_step].to(probabilities.device)
    records = []
    for question in torch.unique(questions[observed & chosen.gt(0)]).tolist():
        question_rows = questions.eq(question)
        targets = torch.unique(chosen[question_rows & observed & chosen.gt(0)])
        if targets.numel() != 1:
            raise ValueError(
                "A question/time step must have exactly one observed solution."
            )
        truth = int(targets.item())
        candidates = torch.unique(
            solutions[question_rows & available & solutions.gt(0)]
        )
        predicted, probability = 0, 0.0
        if candidates.numel():
            utilities = torch.stack(
                [
                    probabilities[
                        :, question_rows & solutions.eq(candidate) & available
                    ].mean(-1)
                    for candidate in candidates
                ],
                dim=-1,
            )
            distribution = torch.softmax(rationality * utilities, dim=-1).mean(0)
            position = int(distribution.argmax())
            predicted = int(candidates[position])
            probability = float(distribution[position])
        true_rows = question_rows & solutions.eq(truth) & observed
        records.append(
            {
                "batch_index": 0,
                "question_index": int(question),
                "true_solution": truth,
                "predicted_solution": predicted,
                "predicted_probability": probability,
                "true_rubric_mask": true_rows,
                "solution_available": bool((true_rows & available).any()),
                "available_solution_indices": candidates.tolist(),
            }
        )
    return records


class IncrementalRubrics:
    """Expand actual model tensors after discovery; restore trained rows per student."""

    _IRT_ROWS = (
        "difficulty",
        "discrimination_raw",
        "fixed_discrimination",
        "guess_logits",
        "fixed_guess",
        "slip_logits",
        "fixed_slip",
        "loading_logits",
    )

    def __init__(self, config, model, source):
        self.config, self.model, self.source = config, model, source
        self.initial = list(source.dataset.incorub_initial_rows)
        if isinstance(model, LIBKTModel):
            self.saved = {
                "emission_model": model.emission_model,
                "num_rubrics": model.num_rubrics,
            }
            if hasattr(model, "semantic_rubric_mask"):
                self.saved["semantic_rubric_mask"] = model.semantic_rubric_mask
        elif isinstance(model, ItemResponseTheory):
            self.saved = {
                key: getattr(model, key)
                for key in self._IRT_ROWS
                if hasattr(model, key)
            }
            self.saved["num_items"] = model.num_items
        elif isinstance(model, DynamicBayesianKnowledgeTracing):
            self.saved = {
                "qmatrix": model.qmatrix,
                "num_rubrics": model.num_rubrics,
                "num_items": model.num_items,
            }
        elif isinstance(model, BayesianKnowledgeTracing):
            self.saved = {"num_rubrics": model.num_rubrics}
        else:
            raise TypeError(f"Unsupported incremental model: {type(model).__name__}")
        self.rows = list(self.initial)

    def reset(self):
        for key, value in self.saved.items():
            setattr(self.model, key, value)
        self.rows = list(self.initial)

    @staticmethod
    def _append(left, right):
        value = torch.cat((left.detach(), right.detach().to(left)), dim=0)
        return (
            nn.Parameter(value, requires_grad=left.requires_grad)
            if isinstance(left, nn.Parameter)
            else value
        )

    def reveal(self, events):
        new_rows = discover_rows(self.source, events, self.rows)
        if not new_rows:
            return []
        model = self.model
        if isinstance(model, BayesianKnowledgeTracing):
            # BKT's guess/slip are global, so discovery adds slots, not parameters.
            model.num_rubrics += len(new_rows)
        else:
            from ..main import step1_construct_prerequisites

            new_schema = rubric_view(self.source.dataset, new_rows)
            new_schema.students = []  # Only emission initialization is needed.
            qmatrix, _, priors = step1_construct_prerequisites(
                self.config,
                new_schema,
                dataset_dir=Path(self.config.data.data_path).parent,
            )
            if isinstance(model, LIBKTModel):
                new_emission = EmissionModel(
                    model.num_skills,
                    len(new_rows),
                    qmatrix=qmatrix,
                    update_qmatrix=model.update_qmatrix == "gradient",
                    init_a=priors["discrimination"],
                    init_b=priors["difficulty"],
                    init_c=priors["guessing"],
                    init_d=priors["slipping"],
                ).to(model.device)
                # Never mutate the trained module retained for the next student.
                emission = copy.copy(model.emission_model)
                emission._parameters = dict(emission._parameters)
                emission._buffers = dict(emission._buffers)
                for name in ("a", "b", "c", "d", "loading"):
                    setattr(
                        emission,
                        name,
                        self._append(
                            getattr(emission, name), getattr(new_emission, name)
                        ),
                    )
                emission.num_rubrics += len(new_rows)
                model.emission_model = emission
                model.num_rubrics += len(new_rows)
                if hasattr(model, "semantic_rubric_mask"):
                    flags = torch.tensor(
                        [
                            r.rubric_type != "testcase"
                            for q in new_schema.questions
                            for r in q.rubrics
                        ],
                        device=model.device,
                    )
                    model.semantic_rubric_mask = self._append(
                        model.semantic_rubric_mask, flags
                    )
            elif isinstance(model, ItemResponseTheory):
                new_items = ItemResponseTheory(
                    num_students=1,
                    num_skills=model.num_skills,
                    num_rubrics=len(new_rows),
                    qmatrix=qmatrix,
                    priors=priors,
                    PL=model.PL,
                    update_qmatrix=model.update_qmatrix,
                    device=model.device,
                )
                for name in self._IRT_ROWS:
                    if hasattr(model, name):
                        setattr(
                            model,
                            name,
                            self._append(
                                getattr(model, name), getattr(new_items, name)
                            ),
                        )
                model.num_items += len(new_rows)
            else:
                new_qmatrix = _as_qmatrix(qmatrix, len(new_rows), model.num_skills).to(
                    model.qmatrix
                )
                model.qmatrix = self._append(model.qmatrix, new_qmatrix)
                model.num_rubrics += len(new_rows)
                model.num_items += len(new_rows)
        self.rows.extend(new_rows)
        return new_rows

    def project(self, batch, horizon):
        """Expose only available rubric columns and completed response metadata."""
        projected = dict(batch)
        for key in ("observations", "mask", "solution_indices"):
            projected[key] = batch[key][:, :horizon, self.rows]
        for key in (
            "rubric_question_indices",
            "rubric_solution_indices",
            "rubric_is_testcase",
        ):
            if key in batch:
                projected[key] = batch[key][..., self.rows]
        projected["length"] = batch["length"].clamp(max=horizon)
        view = rubric_view(self.source.dataset, self.rows)
        questions = {q.id: q for q in view.questions}
        full_questions = {q.id: q for q in self.source.dataset.questions}
        active = set(self.rows)
        metadata = []
        for steps in batch["metadata"]:
            visible_steps = []
            for events in steps[:horizon]:
                visible_events = []
                for event in events:
                    qid = event["question_id"]
                    local = [
                        i
                        for i in range(len(full_questions[qid].rubrics))
                        if self.source.rubric_to_idx[f"{qid}__{i}"] in active
                    ]
                    visible_events.append(
                        {
                            **event,
                            "question": questions[qid],
                            "rubric_scores": [
                                event["rubric_scores"][i]
                                for i in local
                                if i < len(event["rubric_scores"])
                            ],
                        }
                    )
                visible_steps.append(visible_events)
            metadata.append(visible_steps)
        projected["metadata"] = metadata
        return projected

    def initialization_state(self, count):
        """Persist per-student row initializations alongside their discovery time."""
        model = self.model
        if isinstance(model, LIBKTModel):
            values = dict(
                zip(
                    ("discrimination", "difficulty", "guessing", "slipping", "loading"),
                    model.get_emission_constrained(),
                )
            )
        elif isinstance(model, ItemResponseTheory):
            values = {
                "discrimination": model.get_discrimination(),
                "difficulty": model.difficulty,
                "guessing": model.get_guessing(),
                "slipping": model.get_slipping(),
                "loading": model.get_loading_factor(),
            }
        elif isinstance(model, DynamicBayesianKnowledgeTracing):
            values = {"loading": model.qmatrix}
        else:
            return {"shared_emissions": True}
        return {
            key: value[-count:].detach().cpu().tolist() for key, value in values.items()
        }


class IncrementalEvaluator(MLEEvaluator):
    """Use the existing EM/MLE inference rules with per-student rubric expansion."""

    def _predict(self, fit_batch, time_step, em_engine, optimizer, scheduler):
        tc, model = self.config.training, self.model
        if em_engine is not None:
            for _ in range(tc.test_num_epochs):
                trajectories = em_engine.e_step(fit_batch)
                em_engine.m_step(fit_batch, trajectories, optimizer, scheduler)
            with torch.no_grad():
                priors, betas, etas, gammas = model.get_students_constrained(
                    fit_batch["index"]
                )
                trajectories = em_engine._pack_sampled_trajectories(
                    em_engine.e_step(fit_batch)
                )
                next_prob = em_engine._transition_probabilities(
                    trajectories[:, :, -1], betas, etas, gammas
                )
                skills = next_prob.mean(1)
                latent = model.mf_emission_probs(
                    torch.bernoulli(next_prob), *model.get_emission_constrained()
                )
                prediction = model.observation_probabilities(latent.mean(1))
                parameters = self.format_student_parameters(priors, betas, etas, gammas)
                return prediction, latent, skills, parameters
        for _ in range(tc.test_num_epochs):
            if optimizer is None:
                break
            optimizer.zero_grad()
            likelihood, *_ = model.forward(**fit_batch, max_t=time_step)
            if likelihood.requires_grad:
                (-likelihood).backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
        with torch.no_grad():
            if isinstance(model, LIBKTModel):
                _, _, previous = model.forward(**fit_batch, max_t=time_step)
                prior, beta, eta, gamma = model.get_students_constrained(
                    fit_batch["index"]
                )
                skills = model.mf_transition(previous, beta, eta, gamma)
                latent = model.mf_emission_probs(
                    skills, *model.get_emission_constrained()
                )
                return (
                    model.observation_probabilities(latent),
                    latent.unsqueeze(1),
                    skills,
                    self.format_student_parameters(prior, beta, eta, gamma),
                )
            # Append an unobserved target step to obtain the next emission.
            target = dict(fit_batch)
            for key, fill in (
                ("observations", -1),
                ("mask", True),
                ("solution_indices", -1),
            ):
                values = fit_batch[key]
                target[key] = torch.cat(
                    (values, values.new_full((1, 1, values.shape[-1]), fill)), dim=1
                )
            target["length"] = fit_batch["length"] + 1
            _, emissions, state = model.forward(**target, max_t=time_step + 1)
            prediction = emissions[time_step]
            skills = (
                torch.sigmoid(state) if isinstance(model, ItemResponseTheory) else None
            )
            return prediction, prediction.unsqueeze(1), skills, None

    def evaluate(self, test_loader):
        source = self._source_dataset(test_loader)
        session = IncrementalRubrics(self.config, self.model, source)
        em_engine = None
        owns_engine = False
        if (
            isinstance(self.model, LIBKTModel)
            and self.config.training.method.lower() != "mle"
        ):
            em_engine = getattr(self, "em_engine", None)
            if em_engine is None:
                from ..inference.em_trainer_approx_v2 import LIBKTEMTrainerApprox

                em_engine = LIBKTEMTrainerApprox(
                    self.config, self.model, output_dir=self.output_dir
                )
                owns_engine = True
            initializer = LIBKTEMEvaluator(
                self.config, self.model, output_dir=self.output_dir
            )
            initializer.runtime_context = self.runtime_context
            initializer.initialize_eval_student_transition_parameters(test_loader)
        else:
            self.initialize_eval_student_transition_parameters(test_loader)
        self.predictions, self.student_predictions = [], {}
        truths, predictions, joint_truth, joint_predictions = [], [], [], []
        testcase_truth, testcase_predictions = [], []
        true_solutions, predicted_solutions, code_records, discoveries = [], [], [], []
        first_encounters = 0
        hidden_joint_targets = []
        try:
            for original in tqdm(test_loader, desc="Evaluating (incremental)"):
                for row in range(len(original["index"])):
                    session.reset()
                    batch = {
                        key: (
                            value[row : row + 1]
                            if torch.is_tensor(value)
                            else [value[row]]
                        )
                        for key, value in original.items()
                    }
                    student_index = int(batch["index"][0])
                    uid = str(source.dataset.students[student_index].student_id)
                    parameters = list(
                        self.model.get_transition_parameters(batch["index"])
                    )
                    optimizer = (
                        torch.optim.Adam(
                            parameters, lr=self.config.training.test_learning_rate
                        )
                        if parameters
                        else None
                    )
                    scheduler = None
                    decay = self.config.training.test_learning_rate_decay_gamma
                    if optimizer is not None and decay < 1:
                        scheduler = torch.optim.lr_scheduler.ExponentialLR(
                            optimizer, gamma=decay
                        )
                    for time_step in range(int(batch["length"][0])):
                        available = torch.zeros(
                            source.total_rubrics,
                            dtype=torch.bool,
                            device=self.config.training.device,
                        )
                        available[session.rows] = True
                        if time_step > 0:
                            fit_batch = session.project(batch, time_step)
                            # EM's usual test optimizer is rebuilt for each prefix.
                            if em_engine is not None:
                                optimizer = torch.optim.Adam(
                                    parameters,
                                    lr=self.config.training.test_learning_rate,
                                )
                                scheduler = (
                                    torch.optim.lr_scheduler.ExponentialLR(
                                        optimizer, gamma=decay
                                    )
                                    if decay < 1
                                    else None
                                )
                            pred, latent, skills, student_parameters = self._predict(
                                fit_batch, time_step, em_engine, optimizer, scheduler
                            )
                            full_pred = pred.new_zeros((1, source.total_rubrics))
                            full_pred[:, session.rows] = pred
                            full_latent = latent.new_zeros(
                                (latent.shape[1], source.total_rubrics)
                            )
                            full_latent[:, session.rows] = latent[0]
                            rationality = (
                                self.model.get_solution_rationality(batch["index"])[0]
                                if isinstance(self.model, LIBKTModel)
                                or getattr(
                                    self.model, "train_solution_rationality", False
                                )
                                else pred.new_tensor(1.0)
                            )
                            records = solution_records(
                                full_latent, batch, time_step, available, rationality
                            )
                            scored = self.evaluation_observed_mask(batch).to(
                                pred.device
                            )
                            visible_scored = scored & available.view(1, 1, -1)
                            serialization = {**batch, "mask": (~visible_scored).cpu()}
                            prediction_start = len(self.predictions)
                            latent_mean = full_latent.mean(0).unsqueeze(0)
                            self.append_prediction_rows(
                                test_loader,
                                serialization,
                                time_step,
                                full_pred,
                                skill_posteriors=skills,
                                student_parameters=student_parameters,
                                latent_probs=(
                                    latent_mean
                                    if hasattr(self.model, "observation_noise_state")
                                    else None
                                ),
                            )
                            # A first encounter can have no visible rubric targets.
                            student_record = self._student_record(
                                source, student_index, split="test"
                            )
                            if not any(
                                step["time_step"] == time_step
                                for step in student_record["time_steps"]
                            ):
                                step = {"time_step": time_step, "rubric_scores": []}
                                if skills is not None:
                                    step["skill_posterior_probability"] = (
                                        skills[0].detach().cpu().tolist()
                                    )
                                if student_parameters:
                                    step["student_parameters"] = student_parameters[0]
                                student_record["time_steps"].append(step)
                            LIBKTEMEvaluator._annotate_solution_predictions(
                                self,
                                test_loader,
                                serialization,
                                time_step,
                                records,
                                prediction_start=prediction_start,
                            )
                            truth = (
                                batch["observations"][:, time_step]
                                .to(pred.device)
                                .float()
                            )
                            testcase = testcase_rubric_mask(
                                visible_scored[:, time_step],
                                batch.get("rubric_is_testcase"),
                            )
                            semantic = visible_scored[:, time_step] & ~testcase
                            truths.append(truth[semantic])
                            predictions.append(full_pred[semantic])
                            testcase_truth.append(truth[testcase])
                            testcase_predictions.append(full_pred[testcase])
                            for record in records:
                                true_solutions.append(record["true_solution"])
                                predicted_solutions.append(record["predicted_solution"])
                                target = truth[0, record["true_rubric_mask"]]
                                joint_truth.append(target)
                                joint_predictions.append(
                                    full_pred[0, record["true_rubric_mask"]]
                                    if record["true_solution"]
                                    == record["predicted_solution"]
                                    else torch.zeros_like(target)
                                )
                                first_encounters += int(
                                    not record["solution_available"]
                                )
                                if not record["solution_available"]:
                                    hidden_joint_targets.append(
                                        {
                                            "uid": uid,
                                            "time_step": time_step,
                                            "source_question_id": str(
                                                source.dataset.questions[
                                                    int(record["question_index"])
                                                ].id
                                            ),
                                            "true_solution_index": record[
                                                "true_solution"
                                            ],
                                            "predicted_solution_index": record[
                                                "predicted_solution"
                                            ],
                                            "solution_available": False,
                                            "ground_truth_rubric_scores": [
                                                {"score": int(value)}
                                                for value in target.detach()
                                                .cpu()
                                                .tolist()
                                            ],
                                        }
                                    )
                                if skills is not None:
                                    code_record = self._code_generation_record(
                                        test_loader,
                                        batch,
                                        time_step,
                                        record,
                                        latent_mean,
                                        skills,
                                    )
                                    if code_record is not None:
                                        allowed = set(
                                            record["available_solution_indices"]
                                        )
                                        code_record["semantic_rubrics"] = [
                                            r
                                            for r in code_record["semantic_rubrics"]
                                            if r["solution_index"] in allowed
                                        ]
                                        code_record["solution_available"] = record[
                                            "solution_available"
                                        ]
                                        if hasattr(
                                            self.model, "observation_noise_state"
                                        ):
                                            code_record["observation_noise_epsilon"] = (
                                                self.model.epsilon
                                            )
                                            code_record["rubric_probability_target"] = (
                                                "latent_outcome"
                                            )
                                        code_records.append(code_record)
                        new_rows = session.reveal(batch["metadata"][0][time_step])
                        if new_rows:
                            discoveries.append(
                                {
                                    "uid": uid,
                                    "time_step": time_step,
                                    "rubric_rows": new_rows,
                                    "initialization": session.initialization_state(
                                        len(new_rows)
                                    ),
                                }
                            )
        finally:
            session.reset()
            if owns_engine:
                em_engine.close()

        def cat(values):
            return torch.cat(values).detach().cpu() if values else torch.empty(0)

        self.metrics = compute_metrics(cat(truths), cat(predictions), verbose=False)
        if hasattr(self.model, "observation_noise_state"):
            self.metrics["observation_noise_epsilon"] = self.model.epsilon
            self.metrics["rubric_prediction_target"] = "graded_observation"
        accuracy, precision, recall, f1 = self._solution_metrics(
            true_solutions, predicted_solutions
        )
        self.metrics.update(
            solution_accuracy=accuracy,
            solution_precision=precision,
            solution_recall=recall,
            solution_f1=f1,
            solution_balanced_accuracy=compute_solution_balanced_accuracy(
                true_solutions, predicted_solutions
            ),
            incremental_first_encounter_count=first_encounters,
            incremental_discovery_count=len(discoveries),
            rubric_count=int(cat(truths).numel()),
            joint_count=int(cat(joint_truth).numel()),
        )
        self.metrics.update(
            {
                f"joint_{key}": value
                for key, value in compute_metrics(
                    cat(joint_truth), cat(joint_predictions), verbose=False
                ).items()
            }
        )
        if self.config.training.include_testcase_scores:
            self.metrics.update(
                compute_testcase_metrics(cat(testcase_truth), cat(testcase_predictions))
            )
            self.metrics["testcase_count"] = int(cat(testcase_truth).numel())
        save_evaluation_inputs(code_records, self.output_dir)
        (self.output_dir / "incremental_joint_targets.json").write_text(
            json.dumps({"submissions": hidden_joint_targets}, indent=2) + "\n"
        )
        (self.output_dir / "incremental_discoveries.json").write_text(
            json.dumps(discoveries, indent=2) + "\n"
        )
