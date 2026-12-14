CREATE SCHEMA IF NOT EXISTS public_agent;

CREATE TABLE public_agent.turns (
    user_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    turn_number BIGINT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    general_only BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, session_id, turn_number)
);

CREATE TABLE public_agent.summaries (
    user_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    last_turn BIGINT NOT NULL,
    summary TEXT NOT NULL,
    topics JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, session_id),
    FOREIGN KEY (user_id, session_id, last_turn)
        REFERENCES public_agent.turns (user_id, session_id, turn_number)
);
