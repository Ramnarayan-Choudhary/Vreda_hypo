'use client';

import { useState } from 'react';
import { ArrowLeft, Microscope, RefreshCw } from 'lucide-react';

const AI_RESEARCHER_URL = process.env.NEXT_PUBLIC_AI_RESEARCHER_URL || 'http://localhost:7039';

interface AIResearchPageProps {
    onBack: () => void;
}

export default function AIResearchPage({ onBack }: AIResearchPageProps) {
    const [loading, setLoading] = useState(true);
    const [key, setKey] = useState(0);

    return (
        <div style={{
            display: 'flex',
            flexDirection: 'column',
            height: '100vh',
            width: '100%',
            background: 'var(--bg-base, #07070f)',
        }}>
            {/* Header */}
            <div style={{
                display: 'flex',
                alignItems: 'center',
                gap: 10,
                padding: '10px 16px',
                borderBottom: '1px solid var(--border-subtle, #1e1e35)',
                background: 'var(--bg-surface, #0d0d18)',
                flexShrink: 0,
            }}>
                <button
                    onClick={onBack}
                    style={{
                        display: 'inline-flex', alignItems: 'center', gap: 6,
                        border: 'none', background: 'transparent',
                        color: 'var(--text-secondary, #8b8fa3)',
                        fontSize: 13, cursor: 'pointer', padding: '4px 8px',
                        borderRadius: 6,
                        transition: 'color 0.15s',
                    }}
                    onMouseEnter={e => (e.currentTarget.style.color = 'var(--text-primary, #e8eaf0)')}
                    onMouseLeave={e => (e.currentTarget.style.color = 'var(--text-secondary, #8b8fa3)')}
                >
                    <ArrowLeft size={14} />
                    Back
                </button>

                <div style={{ width: 1, height: 18, background: 'var(--border-subtle, #1e1e35)' }} />

                <Microscope size={16} color="var(--accent-indigo-light, #818cf8)" />
                <span style={{
                    fontSize: 14, fontWeight: 600,
                    color: 'var(--text-primary, #e8eaf0)',
                }}>
                    AI Researcher
                </span>
                <span style={{
                    fontSize: 11,
                    color: 'var(--text-muted, #555770)',
                    background: 'rgba(99,102,241,0.1)',
                    border: '1px solid rgba(99,102,241,0.25)',
                    borderRadius: 4, padding: '1px 7px',
                }}>
                    NeurIPS 2025
                </span>

                <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 8 }}>
                    {loading && (
                        <span style={{ fontSize: 12, color: 'var(--text-muted, #555770)' }}>
                            Connecting to AI Researcher...
                        </span>
                    )}
                    <button
                        onClick={() => { setKey(k => k + 1); setLoading(true); }}
                        title="Reload"
                        style={{
                            border: 'none', background: 'transparent',
                            color: 'var(--text-muted, #555770)',
                            cursor: 'pointer', padding: 4, borderRadius: 4,
                            display: 'flex', alignItems: 'center',
                            transition: 'color 0.15s',
                        }}
                        onMouseEnter={e => (e.currentTarget.style.color = 'var(--text-primary, #e8eaf0)')}
                        onMouseLeave={e => (e.currentTarget.style.color = 'var(--text-muted, #555770)')}
                    >
                        <RefreshCw size={14} />
                    </button>
                </div>
            </div>

            {/* iframe */}
            <div style={{ flex: 1, position: 'relative', overflow: 'hidden' }}>
                {loading && (
                    <div style={{
                        position: 'absolute', inset: 0,
                        display: 'flex', flexDirection: 'column',
                        alignItems: 'center', justifyContent: 'center',
                        background: 'var(--bg-base, #07070f)',
                        gap: 16, zIndex: 1,
                    }}>
                        <Microscope size={40} color="rgba(99,102,241,0.5)" />
                        <div style={{ textAlign: 'center' }}>
                            <p style={{ color: 'var(--text-primary, #e8eaf0)', fontSize: 15, fontWeight: 600, margin: '0 0 6px' }}>
                                Loading AI Researcher
                            </p>
                            <p style={{ color: 'var(--text-muted, #555770)', fontSize: 13, margin: 0 }}>
                                Make sure <code style={{ fontSize: 12, background: 'rgba(99,102,241,0.12)', padding: '1px 5px', borderRadius: 3 }}>bash start.sh</code> is running in the AI-Researcher directory
                            </p>
                        </div>
                    </div>
                )}
                <iframe
                    key={key}
                    src={AI_RESEARCHER_URL}
                    style={{
                        width: '100%',
                        height: '100%',
                        border: 'none',
                        display: 'block',
                    }}
                    onLoad={() => setLoading(false)}
                    onError={() => setLoading(false)}
                    title="AI Researcher"
                    allow="clipboard-read; clipboard-write"
                />
            </div>
        </div>
    );
}
