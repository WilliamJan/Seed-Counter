# Pytorch Seed Counter

Counts seeds with pre-trained YOLO26 or custom U-Net segmentation models, trained on images generated in Blender or real images taken through a camera.

## How to run

    python pipeline.py --model yolo --amount 200 --epochs 100

| Argument      | Default | Help                                           |
| ------------- | ------- | ---------------------------------------------- |
| `--model`     | yolo    | `yolo` or `unet`                               |
| `--dataset`   | real    | test on `real` or `blender` images             |
| `--amount`    | 200     | images Blender generates (all splits combined) |
| `--epochs`    | 100     | training epochs                                |
| `--batch`     | 2       | images per training step                       |
| `--imagesize` | 1024    | image size used in training                    |

## TODO

- Make sure pipeline works with U-Net
- Improve U-Net model's results
- Get `live_count.py` to work with U-Net
- Improve `live_count.py` frame rate
- Document and comment files
- Experiment training with both renders and real
- Add comparison of render and real in `README.md`
- Add more classes
