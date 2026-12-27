export interface Conversation {
  id: string
  title: string
  created_at: string
  updated_at: string
  active_run_id: string | null
}

export interface Page<T> {
  items: T[]
  next_cursor: string | null
  has_more: boolean
}

export interface Citation {
  source_id: string
  source_type: 'internal' | 'web'
  title: string | null
  url: string | null
  domain: string | null
  document_id: string | null
  legal_locator: string | null
  effective_date: string | null
}

type Status = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'
type AnswerStatus = 'answered' | 'insufficient_evidence' | 'clarification_required'

export interface Message {
  id: string
  conversation_id: string
  role: 'user' | 'assistant'
  content: string | null
  created_at: string
  run_id: string | null
  in_reply_to_message_id: string | null
  status: Status | 'accepted'
  answer_status: AnswerStatus | null
  sources: Citation[]
  supersedes_message_id: string | null
}

export interface Run {
  id: string
  conversation_id: string
  user_message_id: string
  assistant_message_id: string
  retry_of_run_id: string | null
  status: Status
  answer_status: AnswerStatus | null
  stop_reason: string | null
  progress: { code: string; message: string; updated_at: string } | null
  error: { code: string; message: string; retryable: boolean } | null
  created_at: string
  started_at: string | null
  finished_at: string | null
  queue_time_ms: number | null
  processing_time_ms: number | null
  total_latency_ms: number | null
  latest_event_id: string | null
  execution_mode: 'direct' | 'cloud_tasks'
  events_url: string | null
  execute_url: string | null
  result: Message | null
}

export interface RunEvent {
  schema_version: 1
  run_id: string
  event_id: string
  occurred_at: string
  data: { run?: Run; message?: Message; progress?: Run['progress']; status?: Status }
  kind: string
}
