use std::{sync::{mpsc, Arc, Mutex}, thread};

pub(crate) type Job = Box<dyn FnOnce() + Send + 'static>;

pub(crate) struct ThreadPool {
    workers: Vec<Worker>,
    sender: Option<mpsc::Sender<Job>>,
}

struct Worker {
    handle: Option<thread::JoinHandle<()>>,
}

impl ThreadPool {
    pub(crate) fn new(size: usize) -> ThreadPool {
        assert!(size > 0);

        let (sender, receiver) = mpsc::channel();
        let receiver = Arc::new(Mutex::new(receiver));

        let mut workers = Vec::with_capacity(size);

        push_each! { workers, for _ in 0..size => Worker::new(Arc::clone(&receiver)) }

        ThreadPool {
            workers,
            sender: Some(sender),
        }
    }

    pub(crate) fn execute<F>(&self, f: F) -> Result<(), mpsc::SendError<Job>>
    where
        F: FnOnce() + Send + 'static,
    {
        let job = Box::new(f);
        match self.sender.as_ref() {
            Some(sender) => sender.send(job),
            None => Err(mpsc::SendError(job)),
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        // Close the channel before joining so workers can exit their recv loop.
        drop(self.sender.take());

        // Wait for all workers to finish
        for worker in &mut self.workers {
            apply_if!(let Some(handle) = worker.handle.take() =>
                handle.join().unwrap_or_else(|_| eprintln!("Worker thread panicked")));
        }
    }
}

impl Worker {
    fn new(receiver: Arc<Mutex<mpsc::Receiver<Job>>>) -> Worker {
        let handle = thread::spawn(move || loop {
            let message = receiver.lock().unwrap().recv();
            match message {
                Ok(job) => {
                    job();
                }
                Err(_) => break, // Channel closed
            }
        });

        Worker {
            handle: Some(handle),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropping_the_pool_drains_a_queued_job() {
        use std::time::Duration;

        let deadline = Duration::from_secs(10);
        let pool = ThreadPool::new(1);
        let (release, gate) = mpsc::channel();
        let (send, events) = mpsc::channel();
        let worker = send.clone();
        pool.execute(move || {
            worker.send("running").unwrap();
            gate.recv_timeout(deadline).unwrap();
        })
        .unwrap();
        assert_eq!(events.recv_timeout(deadline).unwrap(), "running");
        let queued = send.clone();
        pool.execute(move || queued.send("queued").unwrap()).unwrap();

        let shutdown = thread::spawn(move || {
            send.send("stopping").unwrap();
            drop(pool);
            send.send("stopped").unwrap();
        });
        assert_eq!(events.recv_timeout(deadline).unwrap(), "stopping");
        // Shutdown must wait while the only worker is still occupied.
        assert_eq!(
            events.recv_timeout(Duration::from_millis(25)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
        release.send(()).unwrap();
        assert_eq!(events.recv_timeout(deadline).unwrap(), "queued");
        assert_eq!(events.recv_timeout(deadline).unwrap(), "stopped");
        shutdown.join().unwrap();
    }
}
