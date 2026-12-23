# Image captioning: recorded run

The notebook trains a model that writes 1 sentence about a picture: a pretrained ConvNeXt image encoder reads the picture, and a Transformer decoder writes the words. This is the real output of 1 command, `./start.sh`. It runs the notebook's own code cells on 80 drawn pictures of colored shapes, on the CPU.

```text
Total images: 80
Train dataset size: 64
Validation dataset size: 8
Test dataset size: 8
Output tensor shape: torch.Size([8, 768, 7, 7])
train loss after epoch 1: 5.065492793917656
train loss after epoch 2: 0.8363803327083588
train loss after epoch 3: 0.42028144374489784
train loss after epoch 4: 0.31410353258252144
train loss after epoch 5: 0.2645484656095505
train loss after epoch 6: 0.20765148103237152
ROUGE-L F1 Score: 0.9285714626312256
New pictures, never shown while learning:
  030.jpg: 'A red circle on a white wall.' (true: 'A red circle on a white wall.')
  000.jpg: 'A red circle on a white wall.' (true: 'A green circle on a white wall.')
  022.jpg: 'A blue square on a white wall.' (true: 'A blue square on a white wall.')
  031.jpg: 'A blue circle on a white wall.' (true: 'A blue circle on a white wall.')
  018.jpg: 'A red triangle on a white wall.' (true: 'A blue triangle on a white wall.')
  028.jpg: 'A red circle on a white wall.' (true: 'A green circle on a white wall.')
  010.jpg: 'A red triangle on a white wall.' (true: 'A red triangle on a white wall.')
  070.jpg: 'A red triangle on a white wall.' (true: 'A blue triangle on a white wall.')
Training loss 5.07 -> 0.21; 4 of 8 captions exactly right; 341 s
OK: the notebook's model trained on the drawn pictures and wrote a caption for each new one
```

Other lines of the output are left out here. All 8 shapes are right and 4 of the 8 colors are wrong: 64 pictures to learn from are few. The score belongs to these drawn pictures and says nothing about photos.

## Run it yourself

```bash
git clone https://github.com/ataturhan21/ImageCaptioner-ConvNeXt_Transformer.git
cd ImageCaptioner-ConvNeXt_Transformer
./start.sh
```

It needs [uv](https://docs.astral.sh/uv/getting-started/installation/), which fetches Python and the libraries. To train on the photos of Flickr8k, follow [Run on Kaggle](https://github.com/ataturhan21/ImageCaptioner-ConvNeXt_Transformer#run-on-kaggle).

[What is proven, and what is not](what-is-proven.md) · [Source code](https://github.com/ataturhan21/ImageCaptioner-ConvNeXt_Transformer)
