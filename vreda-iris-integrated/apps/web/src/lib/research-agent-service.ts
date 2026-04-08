import { spawn } from 'node:child_process';
import fsSync from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { logger } from '@/lib/logger';
import type {
    ResearchAgentResolvedRecord,
    ResearchAgentResult,
    ResearchAgentRunResult,
} from '@/types/research-agent';

const CORPUS_ID_INPUT = /^corpusid:\s*(\d+)$/i;

function resolveResearchAgentDir(): string | null {
    const candidates = [
        process.env.RESEARCH_AGENT_DIR,
        path.resolve(process.cwd(), '../../../Vreda_researchagent'),
        path.resolve(process.cwd(), '../../Vreda_researchagent'),
        path.resolve(process.cwd(), '../Vreda_researchagent'),
    ].filter(Boolean) as string[];

    return candidates.find((candidate) =>
        path.resolve(candidate) &&
        fsSync.existsSync(path.join(candidate, 'code', 'main.py')) &&
        fsSync.existsSync(path.join(candidate, 'code', 'prepare_input.py'))
    ) || null;
}

function resolvePythonBin(researchAgentDir: string): string {
    const venvPython = path.join(researchAgentDir, '.venv', 'bin', 'python');
    if (fsSync.existsSync(venvPython)) {
        return venvPython;
    }
    return process.env.RESEARCH_AGENT_PYTHON || 'python3';
}

function runPythonCommand(
    pythonBin: string,
    args: string[],
    cwd: string,
    timeoutMs: number
): Promise<{ stdout: string; stderr: string }> {
    return new Promise((resolve, reject) => {
        const child = spawn(pythonBin, args, {
            cwd,
            env: process.env,
            stdio: ['ignore', 'pipe', 'pipe'],
        });

        let stdout = '';
        let stderr = '';
        let killedForTimeout = false;

        const timer = setTimeout(() => {
            killedForTimeout = true;
            child.kill('SIGTERM');
        }, timeoutMs);

        child.stdout?.on('data', (chunk: Buffer | string) => {
            stdout += chunk.toString();
        });

        child.stderr?.on('data', (chunk: Buffer | string) => {
            stderr += chunk.toString();
        });

        child.on('error', (error) => {
            clearTimeout(timer);
            reject(error);
        });

        child.on('close', (code) => {
            clearTimeout(timer);
            if (code === 0) {
                resolve({ stdout, stderr });
                return;
            }

            const detail = killedForTimeout
                ? `ResearchAgent command timed out after ${Math.round(timeoutMs / 1000)}s`
                : `ResearchAgent command failed with exit code ${code}`;
            reject(new Error(`${detail}\n${stderr || stdout}`.trim()));
        });
    });
}

async function readJsonlLastLine<T>(filePath: string): Promise<T> {
    const content = await fs.readFile(filePath, 'utf-8');
    const lines = content.split('\n').map((line) => line.trim()).filter(Boolean);
    if (lines.length === 0) {
        throw new Error(`No JSONL records found in ${filePath}`);
    }
    return JSON.parse(lines[lines.length - 1]) as T;
}

async function writeJsonlRecord(filePath: string, record: Record<string, unknown>): Promise<void> {
    await fs.writeFile(filePath, `${JSON.stringify(record)}\n`, 'utf-8');
}

export async function runResearchAgent(input: string, modelName: string): Promise<ResearchAgentRunResult> {
    const researchAgentDir = resolveResearchAgentDir();
    if (!researchAgentDir) {
        throw new Error(
            'ResearchAgent directory not found. Set RESEARCH_AGENT_DIR or ensure ../../../Vreda_researchagent exists from apps/web.'
        );
    }

    const pythonBin = resolvePythonBin(researchAgentDir);
    const runRoot = path.join(researchAgentDir, 'tmp', 'ui-runs');
    await fs.mkdir(runRoot, { recursive: true });
    const runDir = await fs.mkdtemp(path.join(runRoot, 'run-'));
    const inputFilePath = path.join(runDir, 'input.jsonl');
    const resultsFilePath = path.join(runDir, 'results.jsonl');

    const startedAt = Date.now();

    logger.info('Running ResearchAgent from UI', {
        researchAgentDir,
        pythonBin,
        inputPreview: input.slice(0, 160),
        modelName,
        runDir,
    });

    let prepareStdout = '';
    let prepareStderr = '';
    let resolvedInput: ResearchAgentResolvedRecord;

    const corpusIdMatch = input.match(CORPUS_ID_INPUT);
    if (corpusIdMatch) {
        resolvedInput = {
            corpusid: Number(corpusIdMatch[1]),
            source_input: input,
        };
        await writeJsonlRecord(inputFilePath, resolvedInput);
        prepareStdout = `Bypassed resolver and used direct corpus ID: ${resolvedInput.corpusid}`;
    } else {
        const prepare = await runPythonCommand(
            pythonBin,
            ['code/prepare_input.py', '--input', input, '--output', inputFilePath],
            researchAgentDir,
            90_000
        );
        prepareStdout = prepare.stdout;
        prepareStderr = prepare.stderr;
        resolvedInput = await readJsonlLastLine<ResearchAgentResolvedRecord>(inputFilePath);
    }

    const run = await runPythonCommand(
        pythonBin,
        [
            'code/main.py',
            '--data-path', inputFilePath,
            '--knowledge-path', './data/knowledge.jsonl',
            '--model-name', modelName,
            '--results-path', resultsFilePath,
        ],
        researchAgentDir,
        15 * 60_000
    );

    if (!fsSync.existsSync(resultsFilePath)) {
        throw new Error(
            [
                `ResearchAgent finished without writing a results file: ${resultsFilePath}`,
                run.stdout ? `stdout:\n${run.stdout}` : '',
                run.stderr ? `stderr:\n${run.stderr}` : '',
            ].filter(Boolean).join('\n\n')
        );
    }

    const result = await readJsonlLastLine<ResearchAgentResult>(resultsFilePath);

    return {
        resolvedInput,
        inputFilePath,
        resultsFilePath,
        prepareStdout,
        prepareStderr,
        runStdout: run.stdout,
        runStderr: run.stderr,
        result,
        durationMs: Date.now() - startedAt,
    };
}
