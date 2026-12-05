create table if not exists public.chat_sessions (
    session_id text primary key,
    previous_interaction_id text,
    messages jsonb not null default '[]'::jsonb,
    updated_at timestamptz not null default now()
);
