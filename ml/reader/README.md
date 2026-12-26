# The reading network

Turns a small, blurred, compressed picture into a crisp one four times as wide and high
(`models/reader_v1.bin`, 5.4 million weights, half precision). `core/preprocess/src/reader.rs` runs it
on the processor without any library.

Training data are drawings only: every sample is a piece of a public domain (CC0) vector drawing from
[Openclipart](https://huggingface.co/datasets/nyuuzyou/openclipart), drawn once without soft edges and
large (the goal), and once small and then spoilt the way chats and web pages do it (the input). A third
of them get a white rim and a soft shadow like a sticker. No output of any other vectorizer was used.

```
python -m venv env
env\Scripts\activate                            # or: source env/bin/activate
pip install -r requirements.txt      # plus torch for your graphics card
python make_samples.py openclipart_12.jsonl.zst samples/p_12 7
python train.py reader 170 32                    # name, minutes, batch
python export.py reader.pt ../../models/reader_v1.bin
```

The published weights: eight parts of the set, about 300,000 samples, two and a half hours on an RTX 5060.
The two outputs for borders are only used in training; they keep the network from moving edges.
