"""Prometheus metrics for a training run."""
import time

from prometheus_client import Gauge, start_http_server

step = Gauge("train_step", "Last completed training step")
loss = Gauge("train_loss", "Training loss at the last step")
steps_per_sec = Gauge("train_steps_per_second", "Steps per second over the last log window")
samples_per_sec = Gauge("train_samples_per_second", "Samples per second over the last log window")
ckpt_step = Gauge("train_checkpoint_step", "Step of the newest checkpoint")
ckpt_time = Gauge("train_checkpoint_timestamp_seconds", "Unix time of the newest checkpoint")
started = Gauge("train_start_timestamp_seconds", "Unix time the process started")


def serve(port):
    started.set(time.time())
    start_http_server(port)
