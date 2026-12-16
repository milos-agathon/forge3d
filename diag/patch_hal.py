"""Diagnostic only: log every Metal command buffer that runs long or fails."""
import glob, os, shutil, sys
src = sorted(glob.glob(os.path.expanduser("~/.cargo/registry/src/*/wgpu-hal-0.19.5")))[0]
shutil.copytree(src, "vendor-hal")
p = "vendor-hal/src/metal/mod.rs"
t = open(p, encoding="utf-8").read()
old = """            for cmd_buffer in command_buffers {
                cmd_buffer.raw.commit();
            }"""
new = """            for cmd_buffer in command_buffers {
                let diag = block::ConcreteBlock::new(|cb: &metal::CommandBufferRef| {
                    use objc::{msg_send, sel, sel_impl};
                    let start: f64 = unsafe { msg_send![cb, GPUStartTime] };
                    let end: f64 = unsafe { msg_send![cb, GPUEndTime] };
                    let status = cb.status();
                    if end - start > std::env::var("DIAG_CMDBUF_S").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.5) || status != metal::MTLCommandBufferStatus::Completed {
                        eprintln!("DIAG CMDBUF gpu_ms={:.0} status={:?} label={:?}",
                                  (end - start) * 1000.0, status, cb.label());
                    }
                })
                .copy();
                cmd_buffer.raw.add_completed_handler(&diag);
                cmd_buffer.raw.commit();
            }"""
assert t.count(old) == 1
open(p, "w", encoding="utf-8", newline="\n").write(t.replace(old, new))
with open("Cargo.toml", "a", encoding="utf-8", newline="\n") as f:
    f.write('\n[patch.crates-io]\nwgpu-hal = { path = "vendor-hal" }\n')
print("patched", src)
