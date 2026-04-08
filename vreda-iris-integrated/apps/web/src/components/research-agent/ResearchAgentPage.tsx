'use client';

import { useState } from 'react';
import {
    ArrowLeft,
    Bot,
    ExternalLink,
    FlaskConical,
    LoaderCircle,
    Play,
} from 'lucide-react';
import type {
    ResearchAgentFeedback,
    ResearchAgentResult,
    ResearchAgentRunResult,
} from '@/types/research-agent';

interface ResearchAgentPageProps {
    onBack: () => void;
}

function formatDuration(durationMs: number): string {
    const totalSeconds = Math.round(durationMs / 1000);
    const minutes = Math.floor(totalSeconds / 60);
    const seconds = totalSeconds % 60;
    return minutes > 0 ? `${minutes}m ${seconds}s` : `${seconds}s`;
}

function FeedbackBlock({
    title,
    feedbacks,
}: {
    title: string;
    feedbacks?: Record<string, ResearchAgentFeedback>;
}) {
    const entries = Object.entries(feedbacks || {});
    if (entries.length === 0) return null;

    return (
        <div style={{ display: 'grid', gap: 10 }}>
            <div style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-primary, #e8eaf0)' }}>{title}</div>
            {entries.map(([metric, value]) => (
                <div
                    key={metric}
                    style={{
                        border: '1px solid var(--border-subtle, #1e1e35)',
                        borderRadius: 10,
                        padding: 12,
                        background: 'rgba(255,255,255,0.02)',
                    }}
                >
                    <div style={{ display: 'flex', justifyContent: 'space-between', gap: 12, marginBottom: 8 }}>
                        <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-primary, #e8eaf0)' }}>{metric}</span>
                        <span style={{ fontSize: 12, color: 'var(--text-muted, #8b8fa3)' }}>
                            Rating: {value.rating ?? 'N/A'}
                        </span>
                    </div>
                    {value.review && (
                        <div style={{ marginBottom: 8 }}>
                            <div style={{ fontSize: 11, textTransform: 'uppercase', color: 'var(--text-muted, #8b8fa3)', marginBottom: 4 }}>Review</div>
                            <div style={{ whiteSpace: 'pre-wrap', fontSize: 13, color: 'var(--text-secondary, #c8cbda)' }}>{value.review}</div>
                        </div>
                    )}
                    {value.feedback && (
                        <div>
                            <div style={{ fontSize: 11, textTransform: 'uppercase', color: 'var(--text-muted, #8b8fa3)', marginBottom: 4 }}>Feedback</div>
                            <div style={{ whiteSpace: 'pre-wrap', fontSize: 13, color: 'var(--text-secondary, #c8cbda)' }}>{value.feedback}</div>
                        </div>
                    )}
                </div>
            ))}
        </div>
    );
}

function ResultSection({
    label,
    value,
    rationale,
    feedbacks,
}: {
    label: string;
    value?: string | null;
    rationale?: string | null;
    feedbacks?: Record<string, ResearchAgentFeedback>;
}) {
    return (
        <section
            style={{
                border: '1px solid var(--border-subtle, #1e1e35)',
                borderRadius: 14,
                padding: 16,
                background: 'var(--bg-surface, #0d0d18)',
                display: 'grid',
                gap: 14,
            }}
        >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <FlaskConical size={15} color="var(--accent-indigo-light, #818cf8)" />
                <h3 style={{ margin: 0, fontSize: 16, color: 'var(--text-primary, #e8eaf0)' }}>{label}</h3>
            </div>
            <div>
                <div style={{ fontSize: 11, textTransform: 'uppercase', color: 'var(--text-muted, #8b8fa3)', marginBottom: 6 }}>{label}</div>
                <div style={{ whiteSpace: 'pre-wrap', fontSize: 14, color: 'var(--text-primary, #e8eaf0)', lineHeight: 1.55 }}>
                    {value || 'No structured output was parsed for this section.'}
                </div>
            </div>
            <div>
                <div style={{ fontSize: 11, textTransform: 'uppercase', color: 'var(--text-muted, #8b8fa3)', marginBottom: 6 }}>Rationale</div>
                <div style={{ whiteSpace: 'pre-wrap', fontSize: 13, color: 'var(--text-secondary, #c8cbda)', lineHeight: 1.55 }}>
                    {rationale || 'No rationale captured.'}
                </div>
            </div>
            <FeedbackBlock title={`${label} Review`} feedbacks={feedbacks} />
        </section>
    );
}

export default function ResearchAgentPage({ onBack }: ResearchAgentPageProps) {
    const [paperInput, setPaperInput] = useState('https://aclanthology.org/2025.naacl-long.408.pdf');
    const [modelName, setModelName] = useState('gemini-2.5-flash,gemini-2.5-flash-lite');
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [data, setData] = useState<ResearchAgentRunResult | null>(null);

    const handleRun = async () => {
        if (!paperInput.trim()) return;
        setLoading(true);
        setError(null);

        try {
            const response = await fetch('/api/research-agent/run', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    input: paperInput.trim(),
                    modelName: modelName.trim(),
                }),
            });

            const payload = await response.json();
            if (!response.ok) {
                throw new Error(payload.error || 'ResearchAgent run failed.');
            }
            setData(payload);
        } catch (err) {
            setError(err instanceof Error ? err.message : 'ResearchAgent run failed.');
        } finally {
            setLoading(false);
        }
    };

    const result: ResearchAgentResult | null = data?.result || null;

    return (
        <div style={{ display: 'flex', flexDirection: 'column', minHeight: '100vh', background: 'var(--bg-base, #07070f)' }}>
            <div
                style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 10,
                    padding: '12px 18px',
                    borderBottom: '1px solid var(--border-subtle, #1e1e35)',
                    background: 'var(--bg-surface, #0d0d18)',
                    position: 'sticky',
                    top: 0,
                    zIndex: 5,
                }}
            >
                <button
                    onClick={onBack}
                    style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: 6,
                        border: 'none',
                        background: 'transparent',
                        color: 'var(--text-secondary, #8b8fa3)',
                        fontSize: 13,
                        cursor: 'pointer',
                        padding: '4px 8px',
                        borderRadius: 6,
                    }}
                >
                    <ArrowLeft size={14} />
                    Back
                </button>
                <div style={{ width: 1, height: 18, background: 'var(--border-subtle, #1e1e35)' }} />
                <Bot size={16} color="var(--accent-indigo-light, #818cf8)" />
                <span style={{ fontSize: 14, fontWeight: 600, color: 'var(--text-primary, #e8eaf0)' }}>Research Agent</span>
                <span
                    style={{
                        fontSize: 11,
                        color: 'var(--text-muted, #555770)',
                        background: 'rgba(99,102,241,0.1)',
                        border: '1px solid rgba(99,102,241,0.25)',
                        borderRadius: 4,
                        padding: '1px 7px',
                    }}
                >
                    Paper-to-Idea Pipeline
                </span>
            </div>

            <div style={{ width: '100%', maxWidth: 1200, margin: '0 auto', padding: 24, display: 'grid', gap: 18 }}>
                <section
                    style={{
                        border: '1px solid var(--border-subtle, #1e1e35)',
                        borderRadius: 16,
                        padding: 18,
                        background: 'linear-gradient(180deg, rgba(99,102,241,0.10), rgba(13,13,24,0.92))',
                        display: 'grid',
                        gap: 14,
                    }}
                >
                    <div>
                        <h2 style={{ margin: '0 0 6px', fontSize: 20, color: 'var(--text-primary, #e8eaf0)' }}>Run ResearchAgent</h2>
                        <p style={{ margin: 0, color: 'var(--text-secondary, #c8cbda)', fontSize: 14, lineHeight: 1.6 }}>
                            Paste a paper URL, arXiv ID, DOI, or title. The backend resolves it to a Semantic Scholar seed, runs the
                            ResearchAgent pipeline, and returns the generated problem, method, and experiment design.
                        </p>
                    </div>

                    <div style={{ display: 'grid', gap: 12 }}>
                        <div style={{ display: 'grid', gap: 6 }}>
                            <label style={{ fontSize: 12, color: 'var(--text-muted, #8b8fa3)' }}>Paper Input</label>
                            <input
                                value={paperInput}
                                onChange={(e) => setPaperInput(e.target.value)}
                                placeholder="arXiv ID, ACL URL, DOI, or paper title"
                                style={{
                                    width: '100%',
                                    borderRadius: 10,
                                    border: '1px solid var(--border-subtle, #1e1e35)',
                                    background: 'rgba(7,7,15,0.75)',
                                    color: 'var(--text-primary, #e8eaf0)',
                                    padding: '12px 14px',
                                    fontSize: 14,
                                }}
                            />
                        </div>

                        <div style={{ display: 'grid', gap: 6 }}>
                            <label style={{ fontSize: 12, color: 'var(--text-muted, #8b8fa3)' }}>Model</label>
                            <input
                                value={modelName}
                                onChange={(e) => setModelName(e.target.value)}
                                placeholder="gemini-2.5-flash,gemini-2.5-flash-lite"
                                style={{
                                    width: '100%',
                                    borderRadius: 10,
                                    border: '1px solid var(--border-subtle, #1e1e35)',
                                    background: 'rgba(7,7,15,0.75)',
                                    color: 'var(--text-primary, #e8eaf0)',
                                    padding: '12px 14px',
                                    fontSize: 14,
                                }}
                            />
                        </div>

                        <div style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap' }}>
                            <button
                                onClick={handleRun}
                                disabled={loading || !paperInput.trim()}
                                style={{
                                    display: 'inline-flex',
                                    alignItems: 'center',
                                    gap: 8,
                                    border: 'none',
                                    borderRadius: 10,
                                    padding: '10px 16px',
                                    cursor: loading ? 'not-allowed' : 'pointer',
                                    background: 'var(--accent-indigo, #6366f1)',
                                    color: 'white',
                                    opacity: loading ? 0.7 : 1,
                                    fontWeight: 600,
                                }}
                            >
                                {loading ? <LoaderCircle size={15} className="animate-spin" /> : <Play size={15} />}
                                {loading ? 'Running…' : 'Run Research Agent'}
                            </button>
                            <span style={{ fontSize: 12, color: 'var(--text-muted, #8b8fa3)' }}>
                                Typical runtime: 2-4 minutes for one paper.
                            </span>
                        </div>

                        {error && (
                            <div style={{ color: '#fca5a5', fontSize: 13, whiteSpace: 'pre-wrap' }}>
                                {error}
                            </div>
                        )}
                    </div>
                </section>

                {data && (
                    <>
                        <section
                            style={{
                                border: '1px solid var(--border-subtle, #1e1e35)',
                                borderRadius: 14,
                                padding: 16,
                                background: 'var(--bg-surface, #0d0d18)',
                                display: 'grid',
                                gap: 12,
                            }}
                        >
                            <div style={{ display: 'flex', justifyContent: 'space-between', gap: 16, flexWrap: 'wrap' }}>
                                <div>
                                    <div style={{ fontSize: 12, color: 'var(--text-muted, #8b8fa3)', marginBottom: 6 }}>Resolved Paper</div>
                                    <div style={{ fontSize: 18, fontWeight: 600, color: 'var(--text-primary, #e8eaf0)', lineHeight: 1.4 }}>
                                        {data.resolvedInput.title || result?.paper?.title || 'Resolved paper'}
                                    </div>
                                    <div style={{ fontSize: 13, color: 'var(--text-secondary, #c8cbda)', marginTop: 6 }}>
                                        Corpus ID: {data.resolvedInput.corpusid}
                                        {data.resolvedInput.year ? ` • ${data.resolvedInput.year}` : ''}
                                    </div>
                                </div>
                                <div style={{ fontSize: 13, color: 'var(--text-secondary, #c8cbda)' }}>
                                    <div>Duration: {formatDuration(data.durationMs)}</div>
                                    <div>References: {result?.references?.length || 0}</div>
                                    <div>Entities: {result?.entities?.length || 0}</div>
                                </div>
                            </div>

                            {data.resolvedInput.url && (
                                <a
                                    href={data.resolvedInput.url}
                                    target="_blank"
                                    rel="noreferrer"
                                    style={{
                                        display: 'inline-flex',
                                        alignItems: 'center',
                                        gap: 6,
                                        color: 'var(--accent-indigo-light, #818cf8)',
                                        fontSize: 13,
                                        textDecoration: 'none',
                                    }}
                                >
                                    <ExternalLink size={13} />
                                    Open resolved paper
                                </a>
                            )}

                            {result?.paper?.abstract && (
                                <div>
                                    <div style={{ fontSize: 11, textTransform: 'uppercase', color: 'var(--text-muted, #8b8fa3)', marginBottom: 6 }}>Abstract</div>
                                    <div style={{ whiteSpace: 'pre-wrap', fontSize: 13, color: 'var(--text-secondary, #c8cbda)', lineHeight: 1.6 }}>
                                        {result.paper.abstract}
                                    </div>
                                </div>
                            )}
                        </section>

                        <div style={{ display: 'grid', gap: 16 }}>
                            <ResultSection
                                label="Problem"
                                value={result?.problem}
                                rationale={result?.problem_rationale}
                                feedbacks={result?.problem_feedbacks}
                            />
                            <ResultSection
                                label="Method"
                                value={result?.method}
                                rationale={result?.method_rationale}
                                feedbacks={result?.method_feedbacks}
                            />
                            <ResultSection
                                label="Experiment"
                                value={result?.experiment}
                                rationale={result?.experiment_rationale}
                                feedbacks={result?.experiment_feedbacks}
                            />
                        </div>

                        <section
                            style={{
                                border: '1px solid var(--border-subtle, #1e1e35)',
                                borderRadius: 14,
                                padding: 16,
                                background: 'var(--bg-surface, #0d0d18)',
                                display: 'grid',
                                gap: 12,
                            }}
                        >
                            <h3 style={{ margin: 0, fontSize: 16, color: 'var(--text-primary, #e8eaf0)' }}>Execution Log</h3>
                            <div style={{ display: 'grid', gap: 10 }}>
                                <div>
                                    <div style={{ fontSize: 11, textTransform: 'uppercase', color: 'var(--text-muted, #8b8fa3)', marginBottom: 6 }}>Resolver</div>
                                    <pre
                                        style={{
                                            margin: 0,
                                            whiteSpace: 'pre-wrap',
                                            wordBreak: 'break-word',
                                            fontSize: 12,
                                            color: 'var(--text-secondary, #c8cbda)',
                                            background: 'rgba(255,255,255,0.03)',
                                            borderRadius: 10,
                                            padding: 12,
                                        }}
                                    >
                                        {(data.prepareStdout || data.prepareStderr || 'No resolver log output.').trim()}
                                    </pre>
                                </div>
                                <div>
                                    <div style={{ fontSize: 11, textTransform: 'uppercase', color: 'var(--text-muted, #8b8fa3)', marginBottom: 6 }}>Pipeline</div>
                                    <pre
                                        style={{
                                            margin: 0,
                                            whiteSpace: 'pre-wrap',
                                            wordBreak: 'break-word',
                                            fontSize: 12,
                                            color: 'var(--text-secondary, #c8cbda)',
                                            background: 'rgba(255,255,255,0.03)',
                                            borderRadius: 10,
                                            padding: 12,
                                            maxHeight: 320,
                                            overflow: 'auto',
                                        }}
                                    >
                                        {(data.runStdout || data.runStderr || 'No pipeline log output.').trim()}
                                    </pre>
                                </div>
                            </div>
                        </section>
                    </>
                )}
            </div>
        </div>
    );
}
