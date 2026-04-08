export interface ResearchAgentResolvedRecord {
    corpusid: number;
    title?: string | null;
    year?: number | null;
    url?: string | null;
    externalids?: Record<string, unknown> | null;
    source_input?: string;
}

export interface ResearchAgentFeedback {
    review?: string | null;
    feedback?: string | null;
    rating?: number | null;
}

export interface ResearchAgentResult {
    paper?: {
        title?: string | null;
        abstract?: string | null;
    };
    references?: Array<Record<string, unknown>>;
    entities?: string[];
    problem?: string | null;
    problem_rationale?: string | null;
    problem_feedbacks?: Record<string, ResearchAgentFeedback>;
    method?: string | null;
    method_rationale?: string | null;
    method_feedbacks?: Record<string, ResearchAgentFeedback>;
    experiment?: string | null;
    experiment_rationale?: string | null;
    experiment_feedbacks?: Record<string, ResearchAgentFeedback>;
    history?: Record<string, unknown>;
}

export interface ResearchAgentRunResult {
    resolvedInput: ResearchAgentResolvedRecord;
    inputFilePath: string;
    resultsFilePath: string;
    prepareStdout: string;
    prepareStderr: string;
    runStdout: string;
    runStderr: string;
    result: ResearchAgentResult;
    durationMs: number;
}
