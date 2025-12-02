# Training
Use these scripts to train a custom model against a font. The training script will add random background noise to produced images, and/or you can specify custom textured to overlay the text on (put those in `textures`). Additionally, put in-game screenshots into the `screenshots` directory to produce textures.

## Make Textures
`make-textures.py` produces random textures from screenshots.

## Make Font Images
`images-from-font.py` creates `n` number of images in varying sizes with varying backgrounds from a specified font.

## Training the ONNX
`train-ocr-crnn-to-onnyx.py` trains the model using the produced images.