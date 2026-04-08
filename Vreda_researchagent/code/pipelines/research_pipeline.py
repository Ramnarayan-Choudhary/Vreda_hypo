from typing import Dict
from tqdm.auto import tqdm 

from pipelines.agents import (
    ProblemIdentifier,
    ProblemValidator,
    MethodDeveloper,
    MethodValidator,
    ExperimentDesigner,
    ExperimentValidator,
)
from utils.evaluation import get_avg_feedbacks_score, get_num_feedbacks_scores


class ResearchPipeline:
    def __init__(self, api_client=None, iterations: int = 3):
        self.iterations = max(1, iterations)
        self.problem_identifier = ProblemIdentifier(api_client)
        self.problem_validator = ProblemValidator(api_client)
        self.method_developer = MethodDeveloper(api_client)
        self.method_validator = MethodValidator(api_client)
        self.experiment_designer = ExperimentDesigner(api_client)
        self.experiment_validator = ExperimentValidator(api_client)

        self._labels = [
            'Problem Identifier', 'Problem Validator',
            'Method Developer', 'Method Validator',
            'Experiment Designer', 'Experiment Validator',
        ]
        self._label_width = max(len(s) for s in self._labels)

    def _log(self, message: str) -> None:
        tqdm.write(str(message))

    def _fmt(self, label: str) -> str:
        return f'[{label.ljust(self._label_width)}]'

    def _select_best_candidate(self, candidates: list, content_key: str):
        def score(candidate: Dict):
            feedbacks = candidate.get('feedbacks') or {}
            num_scores = get_num_feedbacks_scores(feedbacks)
            has_content = 1 if candidate.get(content_key) else 0
            avg_score = get_avg_feedbacks_score(feedbacks) if num_scores > 0 else -1
            return (num_scores > 0, avg_score, has_content)

        return max(candidates, key=score)

    def run(self, context: Dict) -> Dict:
        history = {'problems': [], 'methods': [], 'experiments': []}
        self._log(f"{self._fmt('Paper Title')} {context['paper']['title']}")

        # Problem ideation and validation
        for i in range(self.iterations):
            self._log(f"{self._fmt('Problem Identifier')} Iteration {i + 1}/{self.iterations} — generating problem…")
            context.update(self.problem_identifier.run(context))
            
            self._log(f"{self._fmt('Problem Validator')} Iteration {i + 1}/{self.iterations} — validating problem…")
            context.update(self.problem_validator.run(context))
            
            history['problems'].append(
                {
                    'problem': context.get('problem'),
                    'rationale': context.get('problem_rationale'),
                    'feedbacks': context.get('problem_feedbacks'),
                }
            )

        # Select the best-scored problem to use for context
        best_problem = self._select_best_candidate(history['problems'], 'problem')
        context.update(
            problem=best_problem.get('problem'),
            problem_rationale=best_problem.get('rationale'),
            problem_feedbacks=best_problem.get('feedbacks'),
        )

        # Method development and validation
        for i in range(self.iterations):
            self._log(f"{self._fmt('Method Developer')} Iteration {i + 1}/{self.iterations} — proposing method…")
            context.update(self.method_developer.run(context))
            
            self._log(f"{self._fmt('Method Validator')} Iteration {i + 1}/{self.iterations} — validating method…")
            context.update(self.method_validator.run(context))
            
            history['methods'].append(
                {
                    'method': context.get('method'),
                    'rationale': context.get('method_rationale'),
                    'feedbacks': context.get('method_feedbacks'),
                }
            )

        # Select the best-scored method to use for context
        best_method = self._select_best_candidate(history['methods'], 'method')
        context.update(
            method=best_method.get('method'),
            method_rationale=best_method.get('rationale'),
            method_feedbacks=best_method.get('feedbacks'),
        )

        # Experiment design and validation
        for i in range(self.iterations):
            self._log(f"{self._fmt('Experiment Designer')} Iteration {i + 1}/{self.iterations} — designing experiment…")
            context.update(self.experiment_designer.run(context))
            
            self._log(f"{self._fmt('Experiment Validator')} Iteration {i + 1}/{self.iterations} — validating experiment…")
            context.update(self.experiment_validator.run(context))
            
            history['experiments'].append(
                {
                    'experiment': context.get('experiment'),
                    'rationale': context.get('experiment_rationale'),
                    'feedbacks': context.get('experiment_feedbacks'),
                }
            )

        # Select the best-scored experiment to use for context
        best_experiment = self._select_best_candidate(history['experiments'], 'experiment')
        context.update(
            experiment=best_experiment.get('experiment'),
            experiment_rationale=best_experiment.get('rationale'),
            experiment_feedbacks=best_experiment.get('feedbacks'),
        )

        context.update({'history': history})
        return context
