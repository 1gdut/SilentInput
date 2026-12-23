import spatial_worker as early
import tail_replace as late


class Worker(early.Worker, late.ReplaceableWorker):
    """Keep the preceding cache only across a possible same-cut replacement."""

    def clear(self):
        with self.condition:
            super().clear()
            self.saved_cut = None
            self.last_token = self.last_source = None

    def reset(self):
        with self.condition:
            super().reset()
            self.trace_keys = []
            self.retired = None

    def replace_last(self, clip, source):
        with self.condition:
            token = self.last_token
            disposition = super().replace_last(clip, source)
            updated = self.jobs[-1]
            if disposition == "submitted":
                self.retired = token
                updated.predecessor = token
            elif updated.owner is not self.owner:
                # Never reuse an earlier owner's image work on a different turn.
                updated.owner = None
            return disposition

    def stage(self, job):
        with self.condition:
            saved, self.saved_cut = self.saved_cut, None
            if job.generation is not None:
                # An actual preview on the next segment is already past the
                # short-tail window. Free the old frames before allocating more.
                return
            self.trace_keys.append(job.cancel)
            if job.stats in ("pause", "limit"):
                if (
                    job.owner is not None
                    and self.bank is not None
                    and self.bank.owner is job.owner
                ):
                    self.saved_cut = (job.cancel, job.source, self.bank)
            elif (
                getattr(job, "predecessor", None) is not None
                and saved is not None
                and saved[0] is job.predecessor
                and saved[1] == job.source
                and job.owner is saved[2].owner
                and job.owner is not None
            ):
                # The spatial proxy still checks the model, pixels, length
                # and future context of each crop before using a single frame.
                self.bank = saved[2]

    def infer(self, model, job):
        self.stage(job)
        return super().infer(model, job)

    def stats(self):
        with self.condition:
            summary = super().stats()
            # The direct session drains an obsolete result before its replacement.
            # Only the final segments belong in the utilization denominator.
            summary["traces"] = [
                trace
                for event, trace in zip(self.trace_keys, summary["traces"], strict=True)
                if event is not self.retired
            ]
            return summary
