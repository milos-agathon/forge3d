// src/gpu.rs
// Global GPU context helpers and utilities
// Exists to share wgpu device creation across runtime and tests
// RELEVANT FILES: src/vector/polygon.rs, src/vector/point.rs, src/vector/line.rs, src/vector/gpu_extrusion.rs
use crate::core::error::{RenderError, RenderResult};
use once_cell::sync::OnceCell;
use std::{ops::Deref, sync::{Arc, Mutex, MutexGuard}};

pub struct GpuContext {
    pub instance: Arc<wgpu::Instance>,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub adapter: Arc<wgpu::Adapter>,
    /// True when no hardware adapter was found and a software rasterizer
    /// (e.g. WARP on Windows, Mesa lavapipe on Linux) is in use instead.
    pub software_fallback: bool,
    /// Negotiated capability set: what forge3d wanted vs. what the adapter
    /// granted. Replaces the old `Features::empty()` request.
    pub capabilities: crate::core::capabilities::CapabilitySet,
    /// Effective DX12 shader-compiler policy used when the instance was built.
    pub dx12_compiler: &'static str,
}

/// An owned lease on the GPU context for one device generation.
///
/// Cloning the lease retains the same device. Keep the lease while working with
/// resources created on this device, and check it before reusing those resources
/// in a later operation.
#[derive(Clone)]
pub struct GpuContextLease(Arc<GpuGeneration>);

impl GpuContextLease {
    /// The generation number of the device held by this lease.
    pub fn generation(&self) -> u64 {
        self.0.number
    }

    /// Return a `stale_device_generation` error once this device has been lost.
    ///
    /// After loss, acquire a new lease with [`try_ctx`] and recreate GPU
    /// resources from their CPU inputs.
    pub fn check_live(&self) -> RenderResult<()> {
        self.0.check_handle()
    }
}

impl Deref for GpuContextLease {
    type Target = GpuContext;

    fn deref(&self) -> &Self::Target {
        &self.0.context
    }
}

static CTX: Mutex<Option<Arc<GpuGeneration>>> = Mutex::new(None);
// The legacy borrowed lookup can retain one device.
static BORROWED_CTX: OnceCell<Arc<GpuGeneration>> = OnceCell::new();

/// An explicit poison request has no evidence of a recoverable device loss.
static POISONED: OnceCell<String> = OnceCell::new();

/// Mark the global GPU context as unusable for a reason supplied by the caller.
pub fn poison_context(reason: String) {
    let _ = POISONED.set(reason);
}

#[derive(Clone, Debug)]
pub(crate) struct DeviceLoss {
    pub(crate) reason: String,
    pub(crate) detail: String,
}

// Bindings can borrow their generation's dummy storage without pinning the device.
#[derive(Debug)]
pub(crate) struct GpuHandleGeneration {
    number: u64,
    loss: Arc<OnceCell<DeviceLoss>>,
    device: std::sync::Weak<wgpu::Device>,
    pub(crate) hybrid_dummy_storage: OnceCell<crate::core::resource_tracker::TrackedBuffer>,
}

impl GpuHandleGeneration {
    pub(crate) fn check_handle(&self) -> RenderResult<()> {
        check_gpu_handle(self.number, &self.loss)
    }

    pub(crate) fn device(&self) -> RenderResult<Arc<wgpu::Device>> {
        self.check_handle()?;
        self.device.upgrade().ok_or_else(|| {
            RenderError::device_coded(
                "stale_device_generation",
                format!("GPU generation {} has been released", self.number),
            )
        })
    }
}

fn check_gpu_handle(number: u64, loss: &OnceCell<DeviceLoss>) -> RenderResult<()> {
    reject_if!(loss.get().is_some() =>
        RenderError::device_coded(
            "stale_device_generation",
            format!("the handle belongs to lost GPU generation {number}"),
        ));
    Ok(())
}

#[derive(PartialEq, Eq)]
enum RecoveryRecord {
    Available,
    Reserved,
    Reported,
}

pub(crate) struct GpuGeneration {
    context: GpuContext,
    pub(crate) number: u64,
    loss: Arc<OnceCell<DeviceLoss>>,
    recovery: Option<(u64, DeviceLoss)>,
    recovery_record: Mutex<RecoveryRecord>,
    pub(crate) dd_capability: OnceCell<Result<crate::core::dd::DdSelftestReport, String>>,
    pub(crate) handles: Arc<GpuHandleGeneration>,
    #[cfg(feature = "resurgam-test-hooks")]
    pub(crate) deterministic_canaries_passed: bool,
}

impl Deref for GpuGeneration {
    type Target = GpuContext;

    fn deref(&self) -> &GpuContext {
        &self.context
    }
}

impl GpuGeneration {
    pub(crate) fn loss(&self) -> Option<&DeviceLoss> {
        self.loss.get()
    }

    pub(crate) fn check_live(&self) -> RenderResult<()> {
        apply_if!(let Some(loss) = self.loss() =>
            return Err(RenderError::device_coded(
                "device_lost",
                format!(
                    "generation {} ({}): {}",
                    self.number, loss.reason, loss.detail
                ),
            )));
        Ok(())
    }

    pub(crate) fn check_handle(&self) -> RenderResult<()> {
        check_gpu_handle(self.number, &self.loss)
    }

    pub(crate) fn checked_lease(self: &Arc<Self>) -> RenderResult<Arc<Self>> {
        self.check_handle()?;
        Ok(self.capture_lease())
    }

    fn capture_lease(self: &Arc<Self>) -> Arc<Self> {
        crate::core::certificate::observe_gpu_generation(self, false);
        Arc::clone(self)
    }

    pub(crate) fn reserve_recovery(&self) -> bool {
        return_if!(self.recovery.is_none() => false);
        let mut record = self.recovery_record.lock().unwrap_or_else(|e| e.into_inner());
        return_if!(*record != RecoveryRecord::Available => false);
        *record = RecoveryRecord::Reserved;
        true
    }

    pub(crate) fn release_recovery(&self) {
        let mut record = self.recovery_record.lock().unwrap_or_else(|e| e.into_inner());
        apply_if!(*record == RecoveryRecord::Reserved => *record = RecoveryRecord::Available)
    }

    pub(crate) fn publish_recovery(
        &self,
        reserved: bool,
        observed_transition: bool,
    ) -> Option<(u64, &DeviceLoss, String)> {
        let (previous, loss) = self.recovery.as_ref()?;
        let mut record = self.recovery_record.lock().unwrap_or_else(|e| e.into_inner());
        return_if!(!reserved && !observed_transition && *record != RecoveryRecord::Available => None);
        *record = RecoveryRecord::Reported;
        drop(record);
        Some((*previous, loss, self.recovery_detail()))
    }

    fn recovery_detail(&self) -> String {
        let info = self.adapter.get_info();
        format!(
            "{} ({:?}), vendor {}, device {}, driver {} {}, identity {:?}",
            info.name, info.backend, info.vendor, info.device, info.driver, info.driver_info,
            physical_adapter_identity(&self.adapter),
        )
    }

    /// wgpu 0.19 forwards a HAL device-loss error from submit/poll as a fatal
    /// panic without invoking its loss callback. Recognize the exact upstream
    /// DeviceError::Lost cause, or a callback already observed on this device.
    /// All other panics retain their original behavior.
    pub(crate) fn run_on_live_device<T, E: From<RenderError>>(
        &self,
        render: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        self.check_live()?;
        let result = value_or!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(render)), result, panic => {
                let message = panic.downcast_ref::<String>().map(String::as_str);
                if let Some(message) = message.filter(|message| {
                    message.starts_with("Error in Queue::submit:")
                        || message.starts_with("Error in Device::poll:")
                }) {
                    if is_driver_device_loss(message)
                    {
                        record_loss(&self.loss, self.number, "Unknown", message);
                    }
                    self.check_live()?;
                }
                std::panic::resume_unwind(panic);
            },
        );
        self.check_live()?;
        result
    }
}

fn lock_generation() -> MutexGuard<'static, Option<Arc<GpuGeneration>>> {
    CTX.lock().unwrap_or_else(|poison| poison.into_inner())
}

pub(crate) fn current_generation() -> Option<Arc<GpuGeneration>> {
    lock_generation().clone()
}

fn record_loss(slot: &OnceCell<DeviceLoss>, generation: u64, reason: &str, detail: &str) {
    slot.get_or_init(|| {
        let loss = DeviceLoss {
            reason: reason.to_owned(),
            detail: detail.to_owned(),
        };
        crate::core::degradation::record_process_degradation(
            "device_lost",
            &generation.to_string(),
            &format!("{reason}: {detail}"),
        );
        loss
    });
}

fn is_driver_device_loss(message: &str) -> bool {
    message.lines().any(|line| line.trim() == "Parent device is lost")
}

/// Peek at the live context through the borrowed API without initializing a
/// device. The borrowed context is unavailable after its loss.
pub fn ctx_if_initialized() -> Option<&'static GpuContext> {
    let current = current_generation()?;
    let borrowed = BORROWED_CTX.get_or_init(|| Arc::clone(&current));
    (borrowed.number == current.number && borrowed.loss().is_none()).then_some(&borrowed.context)
}

/// Register a read mapping and deliver the GPU result to a blocking receiver.
pub(crate) fn map_read_channel(
    slice: &wgpu::BufferSlice<'_>,
) -> std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>> {
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    receiver
}

/// Register a read mapping whose result can be awaited by the caller.
pub(crate) fn map_read_oneshot(
    slice: &wgpu::BufferSlice<'_>,
) -> futures_intrusive::channel::shared::OneshotReceiver<Result<(), wgpu::BufferAsyncError>> {
    let (sender, receiver) = futures_intrusive::channel::shared::oneshot_channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    receiver
}

/// Decode a completed read mapping, releasing its view before unmapping its buffer.
pub(crate) fn read_mapped<T>(
    buffer: &wgpu::Buffer,
    slice: &wgpu::BufferSlice<'_>,
    decode: impl FnOnce(&[u8]) -> T,
) -> T {
    let data = slice.get_mapped_range();
    let result = decode(&data);
    drop(data);
    buffer.unmap();
    result
}

pub(crate) fn read_mapped_vec<T: bytemuck::Pod>(
    buffer: &wgpu::Buffer,
    slice: &wgpu::BufferSlice<'_>,
) -> Vec<T> {
    read_mapped(buffer, slice, |data| bytemuck::cast_slice(data).to_vec())
}

/// Block until every submission on `device` has actually completed.
///
/// Use this instead of `device.poll(wgpu::Maintain::Wait)`. wgpu-core 0.19
/// waits at most `CLEANUP_WAIT_MS` (5 s) for `Maintain::Wait`, ignores the
/// timeout, and then retires every active submission: it resets command pools
/// and destroys buffers that the device may still be executing. Software
/// Vulkan (lavapipe) can take longer than 5 s for one submission and then runs
/// freed command buffers (`VUID-vkResetCommandPool-commandPool-00040`). A
/// `Maintain::Poll` reads the real fence value, so polling until the queue is
/// empty never retires unfinished work. On WebGPU, `poll` reports an empty
/// queue immediately because the browser polls the device.
///
/// The GL backend keeps `Maintain::Wait`. wgpu-hal 0.19 GLES creates the
/// submission fence without flushing and `Maintain::Poll` only reads its
/// status, so an unflushed fence may never signal and a poll loop could spin
/// forever. Only the `Wait` path flushes (`SYNC_FLUSH_COMMANDS_BIT`). GL hands
/// commands to the driver at submit time and defers deletion of objects still
/// in use, so the 5 s early retirement does not free memory the GPU is reading.
pub fn wait_for_device_idle(device: &wgpu::Device) {
    exit_if!(device_is_gl(device) => device.poll(wgpu::Maintain::Wait); return);
    while !device.poll(wgpu::Maintain::Poll).is_queue_empty() {
        std::thread::yield_now();
    }
    #[cfg(target_os = "macos")]
    refuse_ignored_metal_work(device);
}

/// Confirm that the GPU is still executing this device's work.
///
/// After the macOS GPU watchdog kills command buffers on a queue, Metal
/// ignores every later one on that queue, and wgpu 0.19 reports them as
/// complete without error, so a readback returns whatever its buffer held
/// before (see
/// [`crate::core::metal_watchdog`]). Readers call this once their transfer
/// has completed and before they use its bytes. On Metal it copies a nonce
/// through the device's own queue; when Metal did not execute the copy, the
/// current generation is marked lost and a `device_lost` error is returned,
/// so the next lease builds a device whose queue executes again. Other
/// backends report such faults through wgpu as device loss, so this is a
/// no-op there.
pub(crate) fn confirm_gpu_work_executed(device: &wgpu::Device) -> RenderResult<()> {
    #[cfg(target_os = "macos")]
    if let Some(detail) = crate::core::metal_watchdog::ignored_work(device) {
        let message = format!(
            "Metal is not executing this device's GPU work after GPU errors: {detail}; \
             results would be stale or blank"
        );
        // The holder lock may already be held on this thread; the caller's
        // lease then records the loss through run_on_live_device instead.
        if let Ok(current) = CTX.try_lock() {
            apply_if!(let Some(generation) = current.as_ref().filter(|generation| {
                std::ptr::eq(&*generation.context.device, device)
            }) => record_loss(&generation.loss, generation.number, "Unknown", &message));
        }
        return Err(RenderError::device_coded("device_lost", message));
    }
    #[cfg(not(target_os = "macos"))]
    let _ = device;
    Ok(())
}

/// The waits cannot return an error, so they raise the device-loss panic
/// that `GpuGeneration::run_on_live_device` converts into `device_lost`.
#[cfg(target_os = "macos")]
fn refuse_ignored_metal_work(device: &wgpu::Device) {
    return_if!(std::thread::panicking());
    if let Err(error) = confirm_gpu_work_executed(device) {
        panic!("Error in Device::poll: {error}\nParent device is lost");
    }
}

/// Block until `submission`, and everything submitted before it, has actually
/// completed.
///
/// Use this instead of `device.poll(wgpu::Maintain::WaitForSubmissionIndex(_))`.
/// wgpu-core 0.19 caps that wait at the same 5 s as `Maintain::Wait` and then
/// treats the submission as complete: it resolves pending `map_async`
/// readbacks, which then read buffers the GPU has not written yet, and it frees
/// resources the GPU may still be executing. The Metal backend records command
/// buffers with unretained references, so on a slow device (the paravirtual
/// GPU of hosted macOS runners) that early retirement corrupted the queue and
/// every later compute readback in the process came back zero. `Poll` reads the
/// real fence value, so waiting for an empty queue never retires unfinished
/// work. The GL backend keeps the index wait for the reason given in
/// [`wait_for_device_idle`].
pub fn wait_for_submission(device: &wgpu::Device, submission: wgpu::SubmissionIndex) {
    exit_if!(device_is_gl(device) =>
        device.poll(wgpu::Maintain::WaitForSubmissionIndex(submission)); return);
    wait_for_device_idle(device);
}

/// wgpu-core 0.19.4 stores the backend in the top 3 bits of every id
/// (`id.rs` `BACKEND_SHIFT`, value 4 = GL), and native `Device::global_id` is
/// that raw id. `Device::as_hal::<Gles>` is not usable here: it looks the id up
/// in the GL registry by slot without checking the backend, so a live GL device
/// in the same slot misclassifies a Vulkan device or panics on the epoch check.
/// `Id::inner` is a hidden testing API, so the unit test below pins this
/// against every local adapter with all devices alive at once.
fn device_is_gl(device: &wgpu::Device) -> bool {
    device.global_id().inner() >> 61 == 4
}

/// Backend name of the already-initialized GPU context, if one exists.
///
/// Returns `None` when no context has been created yet (peeks `CTX` without
/// forcing initialization), so callers can decide whether a backend pin can
/// still be honored via `WGPU_BACKENDS`.
pub fn active_backend() -> Option<String> {
    current_generation().map(|c| format!("{:?}", c.adapter.get_info().backend).to_lowercase())
}

/// Adapter that owns the initialized global render context, if any.
#[cfg(feature = "extension-module")]
pub(crate) fn active_adapter_info() -> Option<(wgpu::AdapterInfo, bool)> {
    current_generation().map(|c| (c.adapter.get_info(), c.software_fallback))
}

/// TERRA-DETERMINATA: deterministic rendering mode.
///
/// When `FORGE3D_DETERMINISTIC` is set (1/true/yes), the process must pin a
/// SINGLE backend via `WGPU_BACKENDS`/`WGPU_BACKEND` before any GPU context
/// creation, and `try_ctx()` asserts the acquired adapter actually runs on that
/// backend before the device/queue exist (i.e. before any queue submission).
/// Determinism failures are loud: missing or ambiguous configuration panics.
///
/// Fast-math policy (verified against wgpu 0.19 / naga 0.19): neither
/// `wgpu::DeviceDescriptor` nor the naga backend writers expose a fast-math /
/// relaxed-precision toggle, so there is no optimization flag to gate off —
/// codegen is already strict. The one codegen degree of freedom wgpu does
/// expose, the DX12 shader compiler choice (`Dx12Compiler`), is pinned to FXC
/// under deterministic mode so HLSL lowering does not depend on which
/// dxcompiler DLLs happen to be installed. For wasm builds, RUSTFLAGS must
/// NOT include `-C target-feature=+relaxed-simd` (relaxed SIMD is
/// nondeterministic by design); the determinism CI matrix documents this.
///
/// Software rasterizer adapters (WARP, lavapipe) and hypervisor-virtualized
/// GPUs (Apple Paravirtual, VirtIO, VMware, ...) are REFUSED under
/// deterministic mode unless `FORGE3D_DETERMINISTIC_ALLOW_SOFTWARE=1` is set
/// (see [`deterministic_allow_software`]): neither is the physical hardware a
/// determinism leg claims to measure, and their hashes must never masquerade
/// as a hardware leg's.
pub fn deterministic_mode() -> bool {
    static LATCHED: OnceCell<bool> = OnceCell::new();
    *LATCHED.get_or_init(|| {
        matches!(
            std::env::var("FORGE3D_DETERMINISTIC")
                .unwrap_or_default()
                .to_lowercase()
                .as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// TERRA-DETERMINATA escape hatch: allow a software rasterizer or
/// hypervisor-virtualized GPU adapter under deterministic mode. Off by
/// default because such adapters are a different "vendor" whose hash must
/// never masquerade as a hardware leg's; set
/// `FORGE3D_DETERMINISTIC_ALLOW_SOFTWARE=1` only for an explicitly
/// software/virtual-labelled determinism leg.
pub fn deterministic_allow_software() -> bool {
    static LATCHED: OnceCell<bool> = OnceCell::new();
    *LATCHED.get_or_init(|| {
        matches!(
            std::env::var("FORGE3D_DETERMINISTIC_ALLOW_SOFTWARE")
                .unwrap_or_default()
                .to_lowercase()
                .as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// TERRA-DETERMINATA: pin a sampler's fixed-function filtering under
/// deterministic mode.
///
/// Vendor texture-unit filtering (linear, anisotropic, mipmap blending, and
/// hardware percentage-closer filtering on comparison samplers) is not
/// IEEE-754 arithmetic: each vendor's texture unit applies its own tap
/// coefficients and accumulation order, and wgpu 0.19 exposes no knob to
/// request correctly-rounded filtering. Any sampler feeding a canonical-path
/// texture lookup therefore runs nearest filtering when `FORGE3D_DETERMINISTIC`
/// is set, removing vendor filter-weight arithmetic. Hardware texel selection
/// remains at the advisory `hardware_sample` sites reported by the IR lint and
/// is covered by the runtime canaries and cross-vendor hash matrix. Normal
/// (non-deterministic) renders keep the requested mode unchanged.
pub fn deterministic_filter_mode(requested: wgpu::FilterMode) -> wgpu::FilterMode {
    select_value!(deterministic_mode() => wgpu::FilterMode::Nearest; otherwise requested)
}

fn is_virtualized_adapter_name(name: &str) -> bool {
    let lowered_name = name.to_lowercase();
    ["paravirtual", "virtio", "vmware", "virtualbox", "qxl"]
        .iter()
        .any(|marker| lowered_name.contains(marker))
}

pub(crate) fn is_physical_proof_adapter(
    adapter_info: &wgpu::AdapterInfo,
    software_fallback: bool,
) -> bool {
    !software_fallback
        && matches!(
            adapter_info.device_type,
            wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
        )
        && !is_virtualized_adapter_name(&adapter_info.name)
}

/// Parse `WGPU_BACKENDS`/`WGPU_BACKEND` into a single requested backend, if set.
/// Returns (raw env value, backend mask for instance creation, expected adapter backend).
///
/// When the variable is set but names no recognized backend, this returns an
/// error rather than silently falling through to the platform default — a bad
/// pin must surface as a catchable Python exception, never be ignored.
pub(crate) fn requested_backend_from_env(
) -> RenderResult<Option<(String, wgpu::Backends, wgpu::Backend)>> {
    use std::env;
    let s = value_or!(
        env::var("WGPU_BACKENDS").or_else(|_| env::var("WGPU_BACKEND")), s, _ => return Ok(None),
    );
    parse_backend_request(s).map(Some)
}

fn parse_backend_request(raw: String) -> RenderResult<(String, wgpu::Backends, wgpu::Backend)> {
    let normalized = raw.trim().to_ascii_lowercase();
    let pair = match normalized.as_str() {
        "metal" => (wgpu::Backends::METAL, wgpu::Backend::Metal),
        "vulkan" => (wgpu::Backends::VULKAN, wgpu::Backend::Vulkan),
        "dx12" => (wgpu::Backends::DX12, wgpu::Backend::Dx12),
        "gl" => (wgpu::Backends::GL, wgpu::Backend::Gl),
        "webgpu" => (wgpu::Backends::BROWSER_WEBGPU, wgpu::Backend::BrowserWebGpu),
        _ => {
            return Err(RenderError::device(format!(
                "Unrecognized or ambiguous WGPU_BACKENDS value '{raw}'. Exactly one backend is required: vulkan|dx12|metal|gl|webgpu"
            )))
        }
    };
    Ok((raw, pair.0, pair.1))
}

/// Instance flags for a forge3d-owned wgpu instance over `backends`.
///
/// wgpu's build-config default enables DEBUG and VALIDATION together in
/// debug builds. DEBUG makes naga embed the complete WGSL source and line
/// table as SPIR-V debug info, and the Vulkan SDK's validation layer
/// (observed with VK_LAYER_KHRONOS_validation 1.4.313 on Windows/NVIDIA)
/// crashes with an access violation while consuming the multi-thousand-line
/// terrain module in that form — either feature alone is fine. Keep
/// VALIDATION's real API coverage in debug builds and drop only the embedded
/// shader sources; `WGPU_DEBUG=1` opts back in and `WGPU_VALIDATION=0` opts
/// out, per wgpu's standard environment convention. Release builds keep
/// wgpu's empty default.
///
/// Deterministic-mode exception: on a DX12-only instance the DEBUG bit is
/// restored even though embedded debug info is unwanted, because it is the
/// only wgpu 0.19 lever that makes wgpu-hal pass
/// D3DCOMPILE_DEBUG | D3DCOMPILE_SKIP_OPTIMIZATION to FXC. Optimizing FXC
/// folds the WGSL `bitcast<f32>(bitcast<u32>)` barrier pair and contracts
/// the surrounding multiply+add into a hardware FMA, which diverges from
/// the unfused SPIR-V lowering (measured on RTX 3070: 7 divergent probe
/// lanes, `i * k + c` contracted through `det_barrier`). Under `-Od` FXC
/// emits the literally spelled mul/add sequence and the DX12 probe output
/// is bit-identical to Vulkan. The flag is applied after `.with_env()` so
/// `WGPU_DEBUG=0` cannot silently strip the contraction pin on a
/// deterministic leg; it is restricted to a DX12-only mask because a mixed
/// instance would reintroduce the Vulkan validation-layer crash.
pub(crate) fn instance_flags(backends: wgpu::Backends) -> wgpu::InstanceFlags {
    let mut flags = (wgpu::InstanceFlags::default() - wgpu::InstanceFlags::DEBUG).with_env();
    apply_if!(deterministic_mode() && backends == wgpu::Backends::DX12 =>
        flags |= wgpu::InstanceFlags::DEBUG);
    flags
}

#[cfg(test)]
pub(crate) async fn request_test_device(
    instance: &wgpu::Instance,
    options: &wgpu::RequestAdapterOptions<'_, '_>,
    descriptor: &wgpu::DeviceDescriptor<'_>,
    missing_adapter: Option<&str>,
    device_failure: Option<&str>,
) -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    let Some(adapter) = instance.request_adapter(options).await else {
        apply_if!(let Some(message) = missing_adapter => eprintln!("{message}"));
        return None;
    };
    match adapter.request_device(descriptor, None).await {
        Ok((device, queue)) => Some((adapter, device, queue)),
        Err(_) => {
            apply_if!(let Some(message) = device_failure => eprintln!("{message}"));
            None
        }
    }
}

#[cfg(test)]
pub(crate) fn default_test_device(
    instance: &wgpu::Instance,
    missing_adapter: Option<&str>,
    device_failure: Option<&str>,
) -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    pollster::block_on(request_test_device(
        instance,
        &wgpu::RequestAdapterOptions::default(),
        &wgpu::DeviceDescriptor::default(),
        missing_adapter,
        device_failure,
    ))
}

#[cfg(all(test, feature = "enable-staging-rings"))]
pub(crate) async fn staging_test_device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let backends = wgpu::Backends::all();
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        flags: instance_flags(backends),
        ..Default::default()
    });
    let (_adapter, device, queue) = request_test_device(
        &instance,
        &wgpu::RequestAdapterOptions::default(),
        &wgpu::DeviceDescriptor::default(),
        None,
        None,
    )
    .await?;
    Some((Arc::new(device), Arc::new(queue)))
}

fn backends_from_env() -> RenderResult<wgpu::Backends> {
    apply_if!(let Some((_, mask, _)) = requested_backend_from_env()? => return Ok(mask));
    if deterministic_mode() {
        return Err(RenderError::device(
            "FORGE3D_DETERMINISTIC is set but WGPU_BACKENDS/WGPU_BACKEND does not name a \
             single backend (metal|vulkan|dx12|gl|webgpu). Deterministic mode requires an \
             explicit backend pin BEFORE any GPU context creation.",
        ));
    }
    #[cfg(target_os = "macos")]
    {
        Ok(wgpu::Backends::METAL)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Ok(wgpu::Backends::all())
    }
}

/// Describe the WGPU_BACKENDS/WGPU_BACKEND environment for error messages.
fn backend_env_description() -> String {
    match std::env::var("WGPU_BACKENDS").or_else(|_| std::env::var("WGPU_BACKEND")) {
        Ok(v) => format!("WGPU_BACKENDS/WGPU_BACKEND set to '{v}'"),
        Err(_) => "WGPU_BACKENDS/WGPU_BACKEND not set".to_string(),
    }
}

/// Lease the current GPU context, initializing or replacing the device as needed.
///
/// Tries a hardware adapter first; when none is available it retries with
/// `force_fallback_adapter: true` so headless hosts can run on a software
/// rasterizer (WARP on Windows, Mesa lavapipe on Linux). Returns an error
/// when there is no usable device. Following a device loss, the first successful
/// acquisition creates a replacement and later acquisitions share it.
pub fn try_ctx() -> RenderResult<GpuContextLease> {
    try_ctx_generation().map(GpuContextLease)
}

/// Lease the live device for an operation that can rebuild its GPU resources.
/// Only this holder recreates devices. Loss callbacks use their own cell and
/// never lock the holder, including when a canary polls the new device.
pub(crate) fn try_ctx_generation() -> RenderResult<Arc<GpuGeneration>> {
    apply_if!(let Some(reason) = POISONED.get() =>
        return Err(RenderError::device(format!("GPU context poisoned: {reason}"))));
    let mut current = lock_generation();
    apply_if!(let Some(live) = current.as_ref().filter(|ctx| ctx.loss().is_none()) =>
        return Ok(live.capture_lease()));

    let next = build_generation(current.as_deref())?;
    next.check_live()?;
    let next = Arc::new(next);
    *current = Some(Arc::clone(&next));
    apply_if!(next.recovery.is_some() =>
        crate::core::degradation::record_process_degradation(
            "device_recovered",
            &next.number.to_string(),
            &next.recovery_detail(),
        ));
    Ok(next.capture_lease())
}

// wgpu 0.19 reports model IDs, which can match across two distinct cards.
// Use the Vulkan 1.1 device ID query through wgpu's existing HAL. The small
// pNext record mirrors VkPhysicalDeviceIDProperties from the Vulkan ABI.
#[cfg(any(
    windows,
    all(unix, not(target_vendor = "apple"), not(target_os = "emscripten"))
))]
pub(crate) fn vulkan_device_identity(adapter: &wgpu::Adapter) -> Option<([u8; 16], [u8; 16])> {
    #[repr(C)]
    struct DeviceIdProperties {
        s_type: i32,
        p_next: *mut std::ffi::c_void,
        device_uuid: [u8; 16],
        driver_uuid: [u8; 16],
        device_luid: [u8; 8],
        device_node_mask: u32,
        device_luid_valid: u32,
    }

    fn default_properties<Device, Properties: Default>(
        _: unsafe extern "system" fn(Device, *mut Properties),
    ) -> Properties {
        Properties::default()
    }

    // SAFETY: the HAL borrow remains live inside the callback. The query
    // writes only the Vulkan properties struct and its aligned pNext record.
    // Neither their pointers nor any HAL handles are retained or destroyed.
    unsafe {
        adapter.as_hal::<wgpu::hal::api::Vulkan, _, _>(|raw| {
            let raw = raw?;
            let instance = raw.shared_instance();
            const VK_API_VERSION_1_1: u32 = (1 << 22) | (1 << 12);
            return_if!(instance.instance_api_version() < VK_API_VERSION_1_1 => None);
            let query = instance
                .raw_instance()
                .fp_v1_1()
                .get_physical_device_properties2;
            let mut id = DeviceIdProperties {
                s_type: 1_000_071_004, // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES
                p_next: std::ptr::null_mut(),
                device_uuid: [0; 16],
                driver_uuid: [0; 16],
                device_luid: [0; 8],
                device_node_mask: 0,
                device_luid_valid: 0,
            };
            let mut properties = default_properties(query);
            properties.p_next = std::ptr::from_mut(&mut id).cast();
            query(raw.raw_physical_device(), &mut properties);
            (id.device_uuid != [0; 16] && id.driver_uuid != [0; 16])
                .then_some((id.device_uuid, id.driver_uuid))
        })
    }
}

#[cfg(not(any(
    windows,
    all(unix, not(target_vendor = "apple"), not(target_os = "emscripten"))
)))]
pub(crate) fn vulkan_device_identity(_adapter: &wgpu::Adapter) -> Option<([u8; 16], [u8; 16])> {
    None
}

fn create_instance(backends: wgpu::Backends, dx12_compiler: &str) -> Arc<wgpu::Instance> {
    let mut desc = wgpu::InstanceDescriptor {
        backends,
        flags: instance_flags(backends),
        ..Default::default()
    };
    apply_if!(dx12_compiler == "fxc" => desc.dx12_shader_compiler = wgpu::Dx12Compiler::Fxc);
    Arc::new(wgpu::Instance::new(desc))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PhysicalAdapterIdentity {
    Vulkan([u8; 16], [u8; 16]),
    #[cfg(windows)]
    Dx12(u32, i32),
    #[cfg(target_os = "macos")]
    Metal(u64),
}

fn physical_adapter_identity(adapter: &wgpu::Adapter) -> Option<PhysicalAdapterIdentity> {
    match adapter.get_info().backend {
        wgpu::Backend::Vulkan => {
            let (device, driver) = vulkan_device_identity(adapter)?;
            Some(PhysicalAdapterIdentity::Vulkan(device, driver))
        }
        #[cfg(windows)]
        wgpu::Backend::Dx12 => {
            // SAFETY: Use the DXGI adapter only within the HAL's borrowed callback.
            // GetDesc2 initializes the descriptor on success and leaves the adapter owned by wgpu.
            unsafe {
                adapter.as_hal::<wgpu::hal::api::Dx12, _, _>(|adapter| {
                    let raw = adapter?.raw_adapter().as_adapter2()?;
                    let mut desc = std::mem::zeroed();
                    return_if!(raw.GetDesc2(&mut desc) < 0 => None);
                    let luid = desc.AdapterLuid;
                    Some(PhysicalAdapterIdentity::Dx12(luid.LowPart, luid.HighPart))
                })
            }
        }
        #[cfg(target_os = "macos")]
        wgpu::Backend::Metal => {
            metal_registry_id(&adapter.get_info().name).map(PhysicalAdapterIdentity::Metal)
        }
        _ => None,
    }
}

/// wgpu-hal names each Metal adapter after its `MTLDevice` and exposes nothing
/// else, so a name that exactly one device carries identifies that GPU by its
/// IORegistry ID. Two GPUs with the same name leave the adapter unverified.
#[cfg(target_os = "macos")]
fn metal_registry_id(name: &str) -> Option<u64> {
    let mut devices = metal::Device::all().into_iter().filter(|device| device.name() == name);
    let device = devices.next()?;
    devices.next().is_none().then(|| device.registry_id())
}

fn reopen_adapter(previous: &GpuGeneration) -> RenderResult<(Arc<wgpu::Instance>, Arc<wgpu::Adapter>)> {
    let info = previous.adapter.get_info();
    let rejected = || {
        RenderError::device_coded(
            "device_recovery_adapter_changed",
            format!(
                "unable to verify the original {} ({:?}) adapter and driver for generation {}",
                info.name, info.backend, previous.number
            ),
        )
    };
    // wgpu 0.19 exposes the device ID as the queue ID even though the two
    // registries recycle IDs independently. A fresh instance keeps them aligned.
    let identity = physical_adapter_identity(&previous.adapter).ok_or_else(rejected)?;
    let backends = wgpu::Backends::from(info.backend);
    let instance = create_instance(backends, previous.dx12_compiler);
    let mut matches = instance
        .enumerate_adapters(backends)
        .into_iter()
        .filter(|adapter| physical_adapter_identity(adapter) == Some(identity));
    let adapter = matches
        .next()
        .filter(|_| matches.next().is_none())
        .ok_or_else(rejected)?;
    Ok((instance, Arc::new(adapter)))
}

pub(crate) fn allow_recovery_adapter_change() -> bool {
    std::env::var("FORGE3D_ALLOW_RECOVERY_ADAPTER_CHANGE").as_deref() == Ok("1")
}

fn build_generation(previous: Option<&GpuGeneration>) -> RenderResult<GpuGeneration> {
    let generation = previous.map_or(1, |ctx| ctx.number + 1);
    let recovery = previous.and_then(|ctx| ctx.loss().cloned().map(|loss| (ctx.number, loss)));
    let allow_adapter_change = allow_recovery_adapter_change();
    let reopened = if let Some(previous) = previous {
        let requested = requested_backend_from_env()?;
        let active = previous.adapter.get_info().backend;
        if let Some((requested, _, _)) = requested.filter(|request| request.2 != active) {
            reject_if!(!allow_adapter_change =>
                RenderError::device_coded(
                    "device_recovery_adapter_changed",
                    format!(
                        "lost generation {} used {active:?}; requested {requested}",
                        previous.number
                    ),
                ));
            None
        } else {
            match reopen_adapter(previous) {
                Ok((instance, adapter)) => Some((
                    instance, adapter, previous.software_fallback, previous.dx12_compiler,
                )),
                Err(_) if allow_adapter_change => None,
                Err(error) => return Err(error),
            }
        }
    } else {
        None
    };
    let (instance, adapter, mut software_fallback, dx12_compiler) = if let Some(reopened) = reopened {
        reopened
    } else {
        let backends = backends_from_env()?;
        // Pin HLSL codegen in deterministic mode (see deterministic_mode).
        let dx12_compiler = if deterministic_mode() { "fxc" } else { "wgpu-default" };
        let instance = create_instance(backends, dx12_compiler);
        let hardware = if deterministic_mode() {
            // Deterministic selection: enumerate every adapter the pinned
            // backend exposes and pick by a fixed order rather than the
            // driver's power-preference heuristic, which can silently resolve
            // to an integrated GPU on dual-adapter hosts. Rank: discrete >
            // integrated > other > virtual > cpu; ties broken by
            // (vendor, device, name) so the choice is reproducible on this
            // machine and attributable in the evidence record.
            fn device_type_rank(t: wgpu::DeviceType) -> u8 {
                match t {
                    wgpu::DeviceType::DiscreteGpu => 0,
                    wgpu::DeviceType::IntegratedGpu => 1,
                    wgpu::DeviceType::Other => 2,
                    wgpu::DeviceType::VirtualGpu => 3,
                    wgpu::DeviceType::Cpu => 4,
                }
            }
            let mut candidates: Vec<(wgpu::AdapterInfo, wgpu::Adapter)> = crate::util::map_collect(
                instance.enumerate_adapters(backends).into_iter(),
                |a| (a.get_info(), a),
            );
            candidates.sort_by(|(a, _), (b, _)| {
                (
                    device_type_rank(a.device_type),
                    a.vendor,
                    a.device,
                    a.name.as_str(),
                )
                    .cmp(&(
                        device_type_rank(b.device_type),
                        b.vendor,
                        b.device,
                        b.name.as_str(),
                    ))
            });
            candidates.into_iter().next().map(|(_, adapter)| adapter)
        } else {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                // LowPower tends to resolve faster and avoids eGPU/discrete probing on macOS
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
        };
        let (adapter, software_fallback) = match hardware {
            Some(adapter) => (adapter, false),
            None => {
                let fallback =
                    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::LowPower,
                        compatible_surface: None,
                        force_fallback_adapter: true,
                    }));
                match fallback {
                    Some(adapter) => (adapter, true),
                    None => {
                        return Err(RenderError::device(format!(
                            "No suitable GPU adapter found (backends tried: {backends:?}; {env}). \
                             A hardware adapter was not found and the software fallback adapter \
                             is also unavailable. Verify GPU drivers are installed, pin a backend \
                             via WGPU_BACKENDS (vulkan|dx12|metal|gl), or install a software \
                             rasterizer for headless use (Windows ships WARP; on Linux install \
                             Mesa's lavapipe).",
                            env = backend_env_description(),
                        )));
                    }
                }
            }
        };

        (
            instance,
            Arc::new(adapter),
            software_fallback,
            dx12_compiler,
        )
    };

    let adapter_info = adapter.get_info();
    apply_if!(adapter_info.device_type == wgpu::DeviceType::Cpu => software_fallback = true);
    if software_fallback {
        log::warn!(
            "forge3d: no hardware GPU adapter found; using software fallback adapter \
                 '{}' ({:?} backend). Rendering will be slow.",
                adapter_info.name,
                adapter_info.backend
            );
        }

        if deterministic_mode() {
            // A software rasterizer (WARP, lavapipe) or a hypervisor-virtualized
            // GPU (e.g. the "Apple Paravirtual device" on hosted macOS runners)
            // is effectively a different "vendor": accepting one under
            // deterministic mode would silently change what a CI leg measures
            // (a software/VM hash instead of the hardware hash the golden pins;
            // measured 2026-07-10: the paravirtual Metal hash is bit-stable but
            // systematically differs from real-hardware goldens). Refuse both
            // unless the caller explicitly opts in for a dedicated leg.
            if !is_physical_proof_adapter(&adapter_info, software_fallback)
                && !deterministic_allow_software()
            {
                let kind = select_value!(software_fallback =>
                    "software rasterizer"; otherwise "hypervisor-virtualized GPU");
                return Err(RenderError::device(format!(
                    "FORGE3D_DETERMINISTIC: only a {kind} adapter is available \
                     ('{}', {:?} backend). Such an adapter is a different \"vendor\" and \
                     its hash would not be comparable to hardware goldens; refusing to \
                     render. Run on a host with a physical GPU for this backend, or set \
                     FORGE3D_DETERMINISTIC_ALLOW_SOFTWARE=1 to explicitly measure this \
                     adapter as its own leg.",
                    adapter_info.name, adapter_info.backend
                )));
            }
            let (raw, _, expected) = requested_backend_from_env()?.ok_or_else(|| {
                RenderError::device(
                    "FORGE3D_DETERMINISTIC requires WGPU_BACKENDS/WGPU_BACKEND to pin one backend",
                )
            })?;
            let actual = adapter_info.backend;
            if actual != expected {
                return Err(RenderError::device(format!(
                    "FORGE3D_DETERMINISTIC: acquired adapter backend {actual:?} does not match \
                     the requested backend '{raw}'. The backend must be locked before any queue \
                     submission; refusing to continue nondeterministically."
            )));
        }
    }

        // Respect the adapter's native limits instead of clamping to downlevel defaults
        // (which cap 2D textures at 2048 and break high-res renders).
        let mut limits = adapter.limits();
        let desired_storage_buffers = 8;
        limits.max_storage_buffers_per_shader_stage = limits
            .max_storage_buffers_per_shader_stage
            .max(desired_storage_buffers);

        // Negotiate the capability set against the adapter's advertised
        // features (records `capability_absent` degradations for anything the
        // adapter cannot grant). Nothing here is hard-required.
        let mut capabilities =
            crate::core::capabilities::CapabilitySet::negotiate(adapter.features());

        if deterministic_mode() {
            // TERRA-DETERMINATA: pin an identical device surface on every
            // adapter — no optional features (each granted feature is a
            // potential codegen path difference), WebGPU-default limits, and
            // CONCORDIA terrain/atmosphere's eight-group layout. The defaults
            // already meet its floor of 8 storage buffers per stage. An adapter that cannot meet the floor fails
            // request_device loudly instead of running a different device
            // configuration. The negotiated capability record is kept for
            // diagnostics; only the granted set is zeroed.
            capabilities.granted = wgpu::Features::empty();
            limits = wgpu::Limits {
                max_bind_groups: 8,
                ..wgpu::Limits::default()
            };
        }

        // Robustness: some drivers advertise features that still fail at
        // request_device time. Requesting a feature must never hard-fail the
        // context, so on error we record a degradation and retry once with an
        // empty feature set before surfacing the original error.
        let (device, queue) = match pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                required_features: capabilities.granted,
                required_limits: limits.clone(),
                label: Some("forge3d-device"),
            },
            None,
        )) {
            Ok(pair) => pair,
            Err(first_err) => {
                capabilities.downgrade_after_request_failure(&first_err.to_string());
                pollster::block_on(adapter.request_device(
                    &wgpu::DeviceDescriptor {
                        required_features: wgpu::Features::empty(),
                        required_limits: limits,
                        label: Some("forge3d-device"),
                    },
                    None,
                ))
                .map_err(|e| {
                    RenderError::device(format!(
                        "request_device failed for adapter '{}' ({:?} backend): {e}. Try updating \
                         GPU drivers, or pin a different backend via WGPU_BACKENDS \
                         (vulkan|dx12|metal|gl).",
                        adapter_info.name, adapter_info.backend,
                    ))
                })?
            }
        };

    let loss = Arc::new(OnceCell::new());
    let error_loss = Arc::clone(&loss);
    // Surface errors that escape scopes without wgpu's default panic handler.
    device.on_uncaptured_error(Box::new(move |error| {
        let detail = error.to_string();
        if is_driver_device_loss(&detail) {
            record_loss(&error_loss, generation, "Unknown", &detail);
        } else {
            crate::core::degradation::record_degradation("uncaptured_gpu_error", "wgpu", &detail);
        }
        log::error!("wgpu uncaptured error: {detail}");
    }));
    let callback_loss = Arc::clone(&loss);
    device.set_device_lost_callback(move |reason, msg| {
        // wgpu-core 0.19 can report ordinary Device::drop as Unknown.
        return_if!(matches!(reason, wgpu::DeviceLostReason::Unknown) && msg == "Device dropped.");
        apply_if!(matches!(
            reason,
            wgpu::DeviceLostReason::Unknown | wgpu::DeviceLostReason::Destroyed
        ) => record_loss(&callback_loss, generation, &format!("{reason:?}"), &msg));
    });

    let check_determinism = deterministic_mode() && !deterministic_allow_software();
    let device = Arc::new(device);
    let handles = Arc::new(GpuHandleGeneration {
        number: generation,
        loss: Arc::clone(&loss),
        device: Arc::downgrade(&device),
        hybrid_dummy_storage: OnceCell::new(),
    });
    let queue = Arc::new(queue);
    #[cfg(target_os = "macos")]
    apply_if!(adapter_info.backend == wgpu::Backend::Metal =>
        crate::core::metal_watchdog::watch(&device, &queue));
    let context = GpuGeneration {
        context: GpuContext {
            instance,
            device,
            queue,
            adapter,
            software_fallback,
            capabilities,
            dx12_compiler,
        },
        number: generation,
        loss,
        recovery,
        recovery_record: Mutex::new(RecoveryRecord::Available),
        dd_capability: OnceCell::new(),
        handles,
        #[cfg(feature = "resurgam-test-hooks")]
        deterministic_canaries_passed: check_determinism,
    };
    context.run_on_live_device(|| {
        // TERRA-DETERMINATA canary gate: under deterministic mode the
        // compute and raster probes must reproduce their committed goldens on
        // THIS adapter before the context serves any work. A mismatch means
        // this backend/driver produces different bits than the pinned reference —
        // refuse rather than render divergently. Adapters explicitly opted in
        // via FORGE3D_DETERMINISTIC_ALLOW_SOFTWARE are their own
        // non-comparable leg and skip the golden check.
        if check_determinism {
            let probe_sha256 = crate::core::det_probe::run_det_probe_on(&context.device, &context.queue)
                .map_err(|err| {
                    RenderError::device(format!(
                        "FORGE3D_DETERMINISTIC arithmetic canary failed on '{}' \
                             ({:?} backend): {err}",
                            adapter_info.name, adapter_info.backend,
                        ))
                    })?
                    .1;
                if probe_sha256 != crate::core::det_probe::EXPECTED_DET_PROBE_SHA256 {
                    return Err(RenderError::device(format!(
                        "FORGE3D_DETERMINISTIC arithmetic canary mismatch on '{}' \
                         ({:?} backend): probe_sha256 {probe_sha256} does not equal the \
                         committed golden {}. This backend/driver computes different \
                         bits than the pinned reference; refusing to run \
                         nondeterministically.",
                        adapter_info.name,
                        adapter_info.backend,
                        crate::core::det_probe::EXPECTED_DET_PROBE_SHA256,
                    )));
                }

                let raster_sha256 = crate::core::det_probe::run_det_raster_on(&context.device, &context.queue)
                    .map_err(|err| {
                        RenderError::device(format!(
                            "FORGE3D_DETERMINISTIC raster canary failed on '{}' \
                             ({:?} backend): {err}",
                            adapter_info.name, adapter_info.backend,
                        ))
                    })?
                    .1;
                if raster_sha256 != crate::core::det_probe::EXPECTED_DET_RASTER_SHA256 {
                    return Err(RenderError::device(format!(
                        "FORGE3D_DETERMINISTIC raster canary mismatch on '{}' \
                         ({:?} backend): raster_sha256 {raster_sha256} does not equal the \
                         committed golden {}. This backend/driver rasterizes different \
                         bits than the pinned reference; refusing to run \
                         nondeterministically.",
                    adapter_info.name,
                    adapter_info.backend,
                    crate::core::det_probe::EXPECTED_DET_RASTER_SHA256,
                )));
            }
        }
        crate::core::dd::initialize_for_context(&context)
    })?;
    Ok(context)
}

/// Align to WebGPU's required bytes-per-row for copies.
/// Panics if the aligned row cannot fit in the API's u32 field.
#[inline]
pub fn align_copy_bpr(unpadded: u32) -> u32 {
    crate::core::texture_layout::align_copy_row(unpadded).expect("Padded texture row exceeds u32")
}

/// Create a small wgpu device for unit tests.
///
/// Returns `None` when no GPU adapter is available (e.g. headless CI runners),
/// allowing tests to skip gracefully instead of panicking.
pub fn create_device_for_test() -> Option<wgpu::Device> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: instance_flags(wgpu::Backends::all()),
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))?;
    // Keep native limits to allow larger render targets in tests as well.
    let mut limits = adapter.limits();
    let desired_storage_buffers = 8;
    limits.max_storage_buffers_per_shader_stage = limits
        .max_storage_buffers_per_shader_stage
        .max(desired_storage_buffers);

    let capabilities = crate::core::capabilities::CapabilitySet::negotiate(adapter.features());
    let device = match pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            required_features: capabilities.granted,
            required_limits: limits.clone(),
            label: Some("forge3d-test-device"),
        },
        None,
    )) {
        Ok((device, _queue)) => device,
        Err(_) => {
            // Some drivers advertise features that fail at request time; retry
            // once with no optional features so tests still get a device.
            pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    label: Some("forge3d-test-device"),
                },
                None,
            ))
            .ok()?
            .0
        }
    };
    Some(device)
}

/// Create device and queue for unit tests (P3-08).
///
/// Returns `None` when no GPU adapter is available (e.g. headless CI runners).
pub fn create_device_and_queue_for_test() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: instance_flags(wgpu::Backends::all()),
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))?;
    let mut limits = adapter.limits();
    let desired_storage_buffers = 8;
    limits.max_storage_buffers_per_shader_stage = limits
        .max_storage_buffers_per_shader_stage
        .max(desired_storage_buffers);

    let capabilities = crate::core::capabilities::CapabilitySet::negotiate(adapter.features());
    let (device, queue) = match pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            required_features: capabilities.granted,
            required_limits: limits.clone(),
            label: Some("forge3d-test-device"),
        },
        None,
    )) {
        Ok(pair) => pair,
        Err(_) => {
            // Retry once with no optional features if a driver advertises a
            // feature that fails at request time.
            pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    label: Some("forge3d-test-device"),
                },
                None,
            ))
            .ok()?
        }
    };
    Some((device, queue))
}

#[cfg(test)]
mod backend_request_tests {
    use super::{
        device_is_gl, is_physical_proof_adapter, is_virtualized_adapter_name,
        parse_backend_request, wait_for_device_idle,
    };

    fn adapter(name: &str, device_type: wgpu::DeviceType) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            name: name.to_string(),
            vendor: 0x10de,
            device: 0x2484,
            device_type,
            driver: String::new(),
            driver_info: String::new(),
            backend: wgpu::Backend::Vulkan,
        }
    }

    #[test]
    fn backend_request_is_exact_and_rejects_ambiguous_or_substring_values() {
        assert_eq!(
            parse_backend_request("vulkan".to_string()).unwrap().2,
            wgpu::Backend::Vulkan
        );
        assert!(parse_backend_request("notvulkan".to_string()).is_err());
        assert!(parse_backend_request("vulkan,dx12".to_string()).is_err());
        assert!(parse_backend_request(String::new()).is_err());
    }

    #[test]
    fn proof_hardware_classifier_recognizes_virtualized_adapter_names() {
        for name in [
            "Apple Paravirtual device",
            "VirtIO GPU",
            "VMware SVGA 3D",
            "VirtualBox Graphics Adapter",
            "QXL display adapter",
        ] {
            assert!(is_virtualized_adapter_name(name), "{name}");
        }
        assert!(!is_virtualized_adapter_name("NVIDIA GeForce RTX 3070"));
        assert!(!is_virtualized_adapter_name("AMD Radeon RX 7900 XTX"));
        assert!(!is_virtualized_adapter_name("Intel Arc A770"));
    }

    #[test]
    fn proof_hardware_classifier_requires_a_physical_gpu_type() {
        assert!(is_physical_proof_adapter(
            &adapter("NVIDIA GeForce RTX 3070", wgpu::DeviceType::DiscreteGpu),
            false
        ));
        assert!(is_physical_proof_adapter(
            &adapter("Intel Arc integrated", wgpu::DeviceType::IntegratedGpu),
            false
        ));
        for device_type in [
            wgpu::DeviceType::Other,
            wgpu::DeviceType::VirtualGpu,
            wgpu::DeviceType::Cpu,
        ] {
            assert!(!is_physical_proof_adapter(
                &adapter("generic adapter", device_type),
                false
            ));
        }
        assert!(!is_physical_proof_adapter(
            &adapter("NVIDIA GeForce RTX 3070", wgpu::DeviceType::DiscreteGpu),
            true
        ));
        assert!(!is_physical_proof_adapter(
            &adapter("Apple Paravirtual device", wgpu::DeviceType::DiscreteGpu),
            false
        ));
    }

    /// Every device stays alive at once, so a GL device and a Vulkan/DX12
    /// device share a registry slot number; a lookup in the GL registry by
    /// slot would misclassify the non-GL device or panic on the epoch check.
    #[test]
    fn wait_for_device_idle_classifies_gl_and_returns_after_real_work() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let devices: Vec<_> = instance
            .enumerate_adapters(wgpu::Backends::all())
            .into_iter()
            .filter_map(|adapter| {
                let info = adapter.get_info();
                pollster::block_on(adapter.request_device(&Default::default(), None))
                    .ok()
                    .map(|(device, queue)| (info, device, queue))
            })
            .collect();
        for (info, device, queue) in &devices {
            assert_eq!(
                device_is_gl(device),
                info.backend == wgpu::Backend::Gl,
                "{info:?}"
            );
            let usage = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
            let make = |label| {
                crate::core::resource_tracker::tracked_create_buffer(
                    device,
                    &wgpu::BufferDescriptor {
                        label: Some(label),
                        size: 1 << 20,
                        usage,
                        mapped_at_creation: false,
                    },
                )
                .unwrap()
            };
            let (src, dst) = (make("wait-src"), make("wait-dst"));
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&src, 0, &dst, 0, 1 << 20);
            queue.submit([encoder.finish()]);
            wait_for_device_idle(device);
            assert!(
                device.poll(wgpu::Maintain::Poll).is_queue_empty(),
                "{info:?}"
            );
            eprintln!(
                "wait_for_device_idle ok on {:?} ({})",
                info.backend, info.name
            );
        }
    }
}
