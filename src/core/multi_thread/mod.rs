//! Multi-threaded command recording system
//!
//! Provides utilities for recording GPU commands across multiple threads,
//! improving parallelization and GPU utilization.

use crate::core::gpu_types::labeled_encoder;
use super::error::RenderResult;
use std::{sync::{mpsc, Arc}, thread, time::Instant};
use wgpu::*;

mod pool;
mod tasks;

use pool::ThreadPool;
pub use tasks::{ClearTask, CommandTask, CopyTask};

/// Handle for a recorded command buffer from a thread
#[derive(Debug)]
pub struct ThreadCommandBuffer {
    /// The recorded command buffer
    pub buffer: CommandBuffer,
    /// Thread ID that recorded this buffer
    pub thread_id: std::thread::ThreadId,
    /// Time taken to record (for profiling)
    pub record_time_ms: f32,
    /// Number of commands recorded (estimate)
    pub command_count: usize,
}

settings_with_defaults! {
    /// Configuration for multi-threaded recording
    #[derive(Debug, Clone)]
    pub struct MultiThreadConfig {
        /// Number of worker threads to use (0 = auto-detect)
        pub thread_count: usize = 0, // Auto-detect
        /// Maximum time to wait for thread completion (milliseconds)
        pub timeout_ms: u64 = 5000, // 5 second timeout
        /// Whether to enable timing/profiling
        pub enable_profiling: bool = false,
        /// Label prefix for command buffers
        pub label_prefix: String = "mt_cmd".to_string(),
    }
}

/// Multi-threaded command recorder
pub struct MultiThreadRecorder {
    /// GPU device reference
    device: Arc<Device>,
    /// GPU queue reference
    queue: Arc<Queue>,
    /// Configuration
    config: MultiThreadConfig,
    /// Thread pool for reuse
    thread_pool: Option<ThreadPool>,
}

impl MultiThreadRecorder {
    /// Create a new multi-threaded recorder
    pub fn new(device: Arc<Device>, queue: Arc<Queue>, config: MultiThreadConfig) -> Self {
        let thread_count = if config.thread_count == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        } else {
            config.thread_count
        };

        let mut recorder_config = config;
        recorder_config.thread_count = thread_count;

        Self {
            device,
            queue,
            config: recorder_config,
            thread_pool: None,
        }
    }

    /// Initialize the thread pool (optional - will be created on first use)
    pub fn initialize_pool(&mut self) -> RenderResult<()> {
        apply_if!(self.thread_pool.is_none() =>
            self.thread_pool = Some(ThreadPool::new(self.config.thread_count)));
        Ok(())
    }

    /// Record commands using multiple threads
    pub fn record_parallel<T: CommandTask + 'static>(
        &mut self,
        tasks: Vec<Arc<T>>,
    ) -> Result<Vec<ThreadCommandBuffer>, Box<dyn std::error::Error + Send>> {
        return_if!(tasks.is_empty() => Ok(Vec::new()));

        // Ensure thread pool is initialized
        self.initialize_pool()
            .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send>)?;

        let start_time = option_if!(self.config.enable_profiling => Instant::now());

        // Channel for collecting results
        let (result_sender, result_receiver) =
            mpsc::channel::<Result<ThreadCommandBuffer, Box<dyn std::error::Error + Send>>>();

        // Spawn tasks across threads
        let mut active_tasks = 0;
        for (task_index, task) in tasks.into_iter().enumerate() {
            let device = Arc::clone(&self.device);
            let queue = Arc::clone(&self.queue);
            let config = self.config.clone();
            let sender = result_sender.clone();

            // Use thread pool or spawn directly
            let job = move || {
                let result = Self::record_task_on_thread(task, device, queue, config, task_index);
                let _ = sender.send(result);
            };

            if let Some(ref pool) = self.thread_pool {
                pool.execute(job).map_err(|_| {
                    Box::new(std::io::Error::new(
                        std::io::ErrorKind::Other,
                        "Failed to submit task to thread pool",
                    )) as Box<dyn std::error::Error + Send>
                })?;
            } else {
                thread::spawn(job);
            }

            active_tasks += 1;
        }

        // Drop the sender so we know when all threads are done
        drop(result_sender);

        // Collect results
        let mut results = Vec::new();
        let timeout = std::time::Duration::from_millis(self.config.timeout_ms);
        let start_wait = Instant::now();

        while active_tasks > 0 {
            match result_receiver.recv_timeout(timeout) {
                Ok(result) => {
                    results.push(result?);
                    active_tasks -= 1;
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    reject_if!(start_wait.elapsed() > timeout =>
                        Box::new(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            "Timeout waiting for multi-threaded command recording",
                        )));
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }

        if let Some(start) = start_time {
            let total_time = start.elapsed().as_millis();
            println!(
                "Multi-thread recording completed in {}ms with {} tasks",
                total_time,
                results.len()
            );
        }

        Ok(results)
    }

    /// Submit recorded command buffers to the GPU queue
    pub fn submit_buffers(&self, buffers: Vec<ThreadCommandBuffer>) -> RenderResult<()> {
        return_if!(buffers.is_empty() => Ok(()));

        let command_buffers: Vec<_> = buffers.into_iter().map(|tcb| tcb.buffer).collect();
        self.queue.submit(command_buffers);

        Ok(())
    }

    /// Record and submit in one operation
    pub fn record_and_submit<T: CommandTask + 'static>(
        &mut self,
        tasks: Vec<Arc<T>>,
    ) -> Result<(), Box<dyn std::error::Error + Send>> {
        let buffers = self.record_parallel(tasks)?;
        self.submit_buffers(buffers)
            .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send>)
    }

    /// Record a single task on a worker thread
    fn record_task_on_thread<T: CommandTask>(
        task: Arc<T>,
        device: Arc<Device>,
        queue: Arc<Queue>,
        config: MultiThreadConfig,
        task_index: usize,
    ) -> Result<ThreadCommandBuffer, Box<dyn std::error::Error + Send>> {
        let thread_id = thread::current().id();
        let start_time = option_if!(config.enable_profiling => Instant::now());

        // Create command encoder
        let mut encoder = labeled_encoder(
            &device,
            &format!(
                "{}_{}_thread_{:?}",
                config.label_prefix, task_index, thread_id
            ),
        );

        // Execute the task
        let command_count = task
            .execute(&mut encoder, &device, &queue)
            .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send>)?;

        // Finish recording
        let buffer = encoder.finish();

        let record_time_ms = if let Some(start) = start_time {
            start.elapsed().as_millis() as f32
        } else {
            0.0
        };

        Ok(ThreadCommandBuffer {
            buffer,
            thread_id,
            record_time_ms,
            command_count,
        })
    }

    field_getters! {
        /// Get configuration
        pub fn config(&self) -> &MultiThreadConfig = &config;

        /// Get thread count
        pub fn thread_count(&self) -> usize = config.thread_count;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multi_thread_config() {
        let config = MultiThreadConfig::default();
        assert_eq!(config.thread_count, 0); // Auto-detect
        assert_eq!(config.timeout_ms, 5000);
        assert!(!config.enable_profiling);

        let custom_config = MultiThreadConfig {
            thread_count: 8,
            timeout_ms: 10000,
            enable_profiling: true,
            label_prefix: "custom".to_string(),
        };
        assert_eq!(custom_config.thread_count, 8);
        assert!(custom_config.enable_profiling);
    }
}
