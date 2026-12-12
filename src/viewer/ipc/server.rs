// src/viewer/ipc_split/server.rs
// TCP server for IPC viewer control

use std::{io::{BufRead, BufReader, Write}, net::{TcpListener, TcpStream}, sync::mpsc, thread};

use super::protocol::{
    ipc_request_to_viewer_cmd, parse_ipc_request, BundleRequest, IpcRequest, IpcResponse,
    ViewerStats,
};
use crate::viewer::event_loop::{
    get_lasso_state, get_pick_events, get_scene_review_state, get_terrain_volumetrics_report,
    take_pending_bundle_load, take_pending_bundle_save,
};
use crate::viewer::viewer_enums::ViewerCmd;

settings_with_defaults! {
    /// IPC server configuration
    pub struct IpcServerConfig {
        pub host: String = "127.0.0.1".to_string(),
        pub port: u16 = 0, // Let OS choose a free port
    }
}

/// Result of starting the IPC server
pub struct IpcServerHandle {
    pub port: u16,
    pub shutdown_tx: mpsc::Sender<()>,
}

fn locked_response<T>(
    state: &std::sync::Mutex<T>,
    failure: &'static str,
    respond: impl FnOnce(&mut T) -> IpcResponse,
) -> IpcResponse {
    match state.lock() {
        Ok(mut guard) => respond(&mut guard),
        Err(_) => IpcResponse::error(failure),
    }
}

fn review_response(
    respond: impl FnOnce(&crate::viewer::scene_review::SceneReviewSnapshot) -> IpcResponse,
) -> IpcResponse {
    locked_response(get_scene_review_state(), "Failed to lock scene review state", |s| respond(s))
}

fn created_id_for_request(req: &IpcRequest) -> Option<u64> {
    match req {
        IpcRequest::AddLabel { id: Some(id), .. }
        | IpcRequest::AddLineLabel { id: Some(id), .. }
        | IpcRequest::AddCurvedLabel { id: Some(id), .. }
        | IpcRequest::AddCallout { id: Some(id), .. } => Some(*id),
        IpcRequest::AddVectorOverlay { id: Some(id), .. } => Some(u64::from(*id)),
        _ => None,
    }
}

fn success_response_for_request(req: &IpcRequest) -> IpcResponse {
    created_id_for_request(req).map_or_else(IpcResponse::success, IpcResponse::with_id)
}

/// Start the IPC server thread that accepts connections and forwards commands
/// to the viewer via the provided sender.
///
/// Returns the actual port the server is listening on (useful when port=0).
pub fn start_ipc_server<F, G>(
    config: IpcServerConfig,
    cmd_sender: F,
    stats_getter: G,
) -> std::io::Result<IpcServerHandle>
where
    F: Fn(ViewerCmd) -> Result<(), String> + Send + Sync + 'static,
    G: Fn() -> ViewerStats + Send + Sync + 'static,
{
    let addr = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&addr)?;
    let actual_port = listener.local_addr()?.port();

    let (shutdown_tx, shutdown_rx) = mpsc::channel::<()>();

    // Wrap in Arc for sharing across connections
    let cmd_sender = std::sync::Arc::new(cmd_sender);
    let stats_getter = std::sync::Arc::new(stats_getter);

    thread::spawn(move || {
        // Set non-blocking to allow shutdown check
        listener
            .set_nonblocking(true)
            .expect("Cannot set non-blocking");

        loop {
            // Check for shutdown signal
            break_if!(shutdown_rx.try_recv().is_ok());

            match listener.accept() {
                Ok((stream, _addr)) => {
                    // Handle connection in a new thread
                    let cmd_sender_clone = std::sync::Arc::clone(&cmd_sender);
                    let stats_getter_clone = std::sync::Arc::clone(&stats_getter);
                    handle_ipc_connection(
                        stream,
                        move |cmd| cmd_sender_clone(cmd),
                        move || stats_getter_clone(),
                    );
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    // No connection yet, sleep briefly
                    thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(e) => {
                    eprintln!("[IPC] Accept error: {}", e);
                }
            }
        }
    });

    Ok(IpcServerHandle {
        port: actual_port,
        shutdown_tx,
    })
}

/// Handle a single IPC connection (reads NDJSON, sends responses)
fn handle_ipc_connection<F, G>(stream: TcpStream, cmd_sender: F, stats_getter: G)
where
    F: Fn(ViewerCmd) -> Result<(), String>,
    G: Fn() -> ViewerStats,
{
    // IMPORTANT: The stream may inherit non-blocking mode from the listener.
    // We must set it to blocking mode for reliable read_line behavior with large messages.
    exit_if!(let Err(e) = stream.set_nonblocking(false) =>
        eprintln!("[IPC] Failed to set blocking mode: {}", e); return);

    // Set timeouts to prevent blocking forever
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(300)));
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(30)));

    // Use larger buffer for handling large JSON messages (e.g., vector overlays with many vertices)
    let mut reader = BufReader::with_capacity(
        4 * 1024 * 1024,
        stream.try_clone().expect("Failed to clone stream"),
    );
    let mut writer = stream;

    let mut line = String::new();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => {
                // EOF - client closed connection
                break;
            }
            Ok(n) => {
                // Debug: log large messages
                if n > 100000 {
                    eprintln!("[IPC] Received large message: {} bytes", n);
                }

                let trimmed = line.trim();
                continue_if!(trimmed.is_empty());

                let response = match parse_ipc_request(trimmed) {
                    Ok(req) => {
                        // Debug: log command type for large messages
                        if line.len() > 100000 {
                            eprintln!(
                                "[IPC] Parsed large request: {:?}",
                                std::mem::discriminant(&req)
                            );
                        }

                        // Handle special requests that return data directly
                        match req {
                            IpcRequest::GetStats => IpcResponse::with_stats(stats_getter()),
                            IpcRequest::PollPickEvents => locked_response(
                                get_pick_events(), "Failed to lock pick event queue", |events| {
                                    let result = events.clone();
                                    events.clear();
                                    IpcResponse::with_pick_events(result)
                                },
                            ),
                            IpcRequest::GetLassoState => locked_response(
                                get_lasso_state(), "Failed to lock lasso state",
                                |state| IpcResponse::with_lasso_state(state.clone()),
                            ),
                            IpcRequest::PollPendingBundleSave => IpcResponse::with_bundle_request(
                                take_pending_bundle_save().map_or_else(
                                    BundleRequest::none, |(path, name)| BundleRequest::save(path, name),
                                ),
                            ),
                            IpcRequest::PollPendingBundleLoad => IpcResponse::with_bundle_request(
                                take_pending_bundle_load().map_or_else(BundleRequest::none, BundleRequest::load),
                            ),
                            IpcRequest::GetTerrainVolumetricsReport => locked_response(
                                get_terrain_volumetrics_report(),
                                "Failed to lock terrain volumetrics report",
                                |report| IpcResponse::with_terrain_volumetrics_report(report.clone()),
                            ),
                            IpcRequest::ListSceneVariants => review_response(|snapshot| {
                                IpcResponse::with_scene_variants(snapshot.scene_variants.clone())
                            }),
                            IpcRequest::ListReviewLayers => review_response(|snapshot| {
                                IpcResponse::with_review_layers(snapshot.review_layers.clone())
                            }),
                            IpcRequest::GetActiveSceneVariant => review_response(|snapshot| {
                                IpcResponse::with_active_scene_variant(snapshot.active_scene_variant.clone())
                            }),
                            IpcRequest::ApplySceneVariant { ref variant_id }
                                if !get_scene_review_state().lock().is_ok_and(|snapshot| {
                                    snapshot.scene_variants.iter().any(|v| &v.id == variant_id)
                                }) =>
                            {
                                IpcResponse::error(format!("Unknown scene variant: {variant_id}"))
                            }
                            IpcRequest::SetReviewLayerVisible { ref layer_id, .. }
                                if !get_scene_review_state().lock().is_ok_and(|snapshot| {
                                    snapshot
                                        .review_layers
                                        .iter()
                                        .any(|layer| &layer.id == layer_id)
                                }) =>
                            {
                                IpcResponse::error(format!("Unknown review layer: {layer_id}"))
                            }
                            // The sender waits for the event loop to commit or reject the command.
                            _ => match ipc_request_to_viewer_cmd(&req) {
                                Ok(Some(cmd)) => match cmd_sender(cmd) {
                                    Ok(()) => success_response_for_request(&req),
                                    Err(e) => {
                                        eprintln!("[IPC] Command error: {}", e);
                                        IpcResponse::error(e)
                                    }
                                },
                                Ok(None) => {
                                    IpcResponse::error("Internal error: unhandled special request")
                                }
                                Err(e) => {
                                    eprintln!("[IPC] Conversion error: {}", e);
                                    IpcResponse::error(e)
                                }
                            },
                        }
                    }
                    Err(e) => {
                        eprintln!("[IPC] Parse error (msg len={}): {}", trimmed.len(), e);
                        IpcResponse::error(e)
                    }
                };

                let response_json = serde_json::to_string(&response)
                    .unwrap_or_else(|_| r#"{"ok":false}"#.to_string());
                exit_if!(let Err(e) = writeln!(writer, "{}", response_json) =>
                    eprintln!("[IPC] Write error: {}", e); break);
                exit_if!(let Err(e) = writer.flush() =>
                    eprintln!("[IPC] Flush error: {}", e); break)
            }
            Err(ref e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                // Timeout - continue waiting for more data
                continue;
            }
            Err(e) => {
                eprintln!("[IPC] Read error: {}", e);
                break;
            }
        }
    }
}
