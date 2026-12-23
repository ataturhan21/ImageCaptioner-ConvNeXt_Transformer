# What is proven

Each claim this project makes, with its proof. "Start check" is `./start.sh`: it runs the notebook's own cells on 80 drawn pictures, and [its output](https://ataturhan21.github.io/ImageCaptioner-ConvNeXt_Transformer/) is recorded. "Saved output" is what the notebook file holds from the Kaggle run of May 2024. The tests are in [`tests`](https://github.com/ataturhan21/ImageCaptioner-ConvNeXt_Transformer/tree/main/tests), and [GitHub Actions](https://github.com/ataturhan21/ImageCaptioner-ConvNeXt_Transformer/actions/workflows/checks.yml) runs them and the start check.

| Claim | Proof | State |
| --- | --- | --- |
| The model writes captions with a pretrained ConvNeXt Small encoder and a Transformer decoder that is trained here | Start check: training loss from 5.07 to 0.21 in 6 passes, a caption for each of 8 new pictures, 4 of them exactly right | proven |
| The encoder gives 768 channels on a 7 × 7 grid | Start check: `Output tensor shape: torch.Size([8, 768, 7, 7])` | proven |
| The notebook prepares data, trains, saves a checkpoint, loads it and writes captions | Start check runs these cells; 4 settings differ, listed in `demo.py` | proven |
| Images are split 80% / 10% / 10% | Start check: 64, 8 and 8 of 80; saved output: 6,472, 809 and 810 of 8,091 | proven |
| The model was trained on Flickr8k with 7 layers: validation loss 3.730, then 3.319 | Saved output of the training cell | proven |
| The 9 losses of the layer and dropout experiment | Saved output of the experiment cell | proven |
| Captions keep their end token, and masks block later words and padding | `test_notebook_data.py`: 4 tests | proven |
| The score compares each caption with its own reference | `test_notebook_evaluation.py`: 2 tests | proven |
| The encoder has its own learning rate, writing uses the same mask as training, and the checkpoint goes to the selected device | `test_notebook_source.py`: 3 checks of the code | proven |

## Not proven yet

| Claim | What is missing | State |
| --- | --- | --- |
| The captions of real photos are good | A score on the 810 test photos; none is saved | not proven |
| The fixes made after May 2024 (learning rate, mask, checkpoint loading) give better captions | A new full training run to compare with | not proven |
| The Kaggle steps work on today's Kaggle | A recorded run; the last 1 is from May 2024 | not proven |
| A checkpoint trained on a graphics card loads on a computer without 1 | A recorded run with such a file; only the setting is checked | not proven |
| 7 layers with dropout 0.3 is the best choice | The experiment's lowest loss was with 6 layers, on 250 pictures | not proven |
