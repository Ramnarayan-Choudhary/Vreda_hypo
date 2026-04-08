import { NextRequest, NextResponse } from 'next/server';
import { createServerSupabaseClient } from '@/lib/supabase/server';
import { logger } from '@/lib/logger';
import { runResearchAgent } from '@/lib/research-agent-service';

export async function POST(request: NextRequest) {
    try {
        const supabase = await createServerSupabaseClient();
        const {
            data: { user },
            error: authError,
        } = await supabase.auth.getUser();

        if (authError || !user) {
            return NextResponse.json({ error: 'Unauthorized' }, { status: 401 });
        }

        const body = await request.json();
        const input = typeof body.input === 'string' ? body.input.trim() : '';
        const modelName = typeof body.modelName === 'string' && body.modelName.trim()
            ? body.modelName.trim()
            : 'gemini-2.5-flash,gemini-2.5-flash-lite';

        if (!input) {
            return NextResponse.json({ error: 'Paper input is required.' }, { status: 400 });
        }

        const data = await runResearchAgent(input, modelName);
        return NextResponse.json(data);
    } catch (error) {
        logger.error(
            'ResearchAgent API error',
            error instanceof Error ? error : new Error(String(error))
        );
        return NextResponse.json(
            { error: error instanceof Error ? error.message : 'Internal server error' },
            { status: 500 }
        );
    }
}
