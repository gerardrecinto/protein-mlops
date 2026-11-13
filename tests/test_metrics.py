import socket
import urllib.request

from protein_mlops import metrics, train


def free_port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def test_metrics_are_served(built, tmp_path):
    port = free_port()
    a = train.parse(["--data", str(built), "--out", str(tmp_path / "r"), "--steps", "10",
                     "--log-every", "5", "--metrics-port", str(port)])
    train.run(a)
    body = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics").read().decode()
    for name in ("train_step 10.0", "train_loss", "train_samples_per_second",
                 "train_checkpoint_step 10.0", "train_checkpoint_timestamp_seconds"):
        assert name in body, name
    assert metrics.started._value.get() > 0
