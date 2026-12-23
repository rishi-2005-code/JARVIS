# Provider outage and recovery verification

On a disposable Home Assistant instance, configure a supported provider with a test key or a local endpoint and keep autonomous service execution disabled. Use only dummy entities and fictional prompts.

1. Record one successful request and its latency.
2. Stop the local endpoint, or use a test endpoint returning an authentication failure. Do not deliberately trigger a real provider rate limit.
3. Confirm the user sees a bounded error rather than a misleading success. Check that no credentials are exposed in the UI or logs.
4. Restore the endpoint and send a new request. Verify that the integration recovers without requiring a full Home Assistant restart, or record the actual recovery requirement.
5. Inspect any queued requests: stale requests should not be replayed as unapproved actions.

Record provider type, error category, recovery duration and integration version. This procedure defines expectations; it does not claim tested behavior.
