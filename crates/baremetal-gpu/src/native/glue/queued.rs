use super::{Job, frame_time::pipeline, run_job};

pub(super) struct Queued(pub(super) Job, Option<std::time::Instant>);
// SAFETY: the `Rc`s and Objective-C objects inside a queued recording are moved by value, never
// cloned or dropped off `TITLE`: the thread that runs the job builds its segments under `TITLE`
// and retires the recording (`retire_list`) like a `Reset` list.
unsafe impl Send for Queued {}

impl Queued {
    pub(super) fn new(job: Job) -> Self {
        let queued = (matches!(job, Job::Submit { .. }) && pipeline::enabled())
            .then(std::time::Instant::now);
        Self(job, queued)
    }

    pub(super) fn run(self) {
        if let Some(queued) = self.1 {
            pipeline::begin(queued);
        }
        run_job(self.0);
        if self.1.is_some() {
            pipeline::finish();
        }
    }
}
