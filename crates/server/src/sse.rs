// SSE helpers module (shared by server and bench if needed).
pub fn format_sse_event(id: &str, data: &str) -> String {
    if id.is_empty() {
        format!("data: {}\n\n", data)
    } else {
        format!("id: {}\ndata: {}\n\n", id, data)
    }
}
