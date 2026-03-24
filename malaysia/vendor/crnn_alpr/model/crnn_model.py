import torch.nn as nn


class BidirectionalLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int) -> None:
        super().__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, bidirectional=True)
        self.embedding = nn.Linear(hidden_size * 2, output_size)

    def forward(self, tensor):
        recurrent, _ = self.rnn(tensor)
        time_steps, batch_size, hidden = recurrent.size()
        recurrent = recurrent.view(time_steps * batch_size, hidden)
        output = self.embedding(recurrent)
        output = output.view(time_steps, batch_size, -1)
        return output


class CRNN(nn.Module):
    def __init__(self, img_height: int, input_channels: int, num_classes: int, hidden_size: int, leaky_relu: bool = False):
        super().__init__()
        assert img_height % 16 == 0, "img_height has to be a multiple of 16"

        kernel_sizes = [3, 3, 3, 3, 3, 3, 2]
        paddings = [1, 1, 1, 1, 1, 1, 0]
        strides = [1, 1, 1, 1, 1, 1, 1]
        channels = [64, 128, 256, 256, 512, 512, 512]

        cnn = nn.Sequential()

        def conv_relu(index: int, batch_norm: bool = False) -> None:
            in_channels = input_channels if index == 0 else channels[index - 1]
            out_channels = channels[index]
            cnn.add_module(
                f"conv{index}",
                nn.Conv2d(in_channels, out_channels, kernel_sizes[index], strides[index], paddings[index]),
            )
            if batch_norm:
                cnn.add_module(f"batchnorm{index}", nn.BatchNorm2d(out_channels))
            activation = nn.LeakyReLU(0.2, inplace=True) if leaky_relu else nn.ReLU(True)
            cnn.add_module(f"relu{index}", activation)

        conv_relu(0)
        cnn.add_module("dropout0", nn.Dropout2d(p=0.5, inplace=False))
        cnn.add_module("pooling0", nn.MaxPool2d(2, 2))
        conv_relu(1)
        cnn.add_module("dropout1", nn.Dropout2d(p=0.2, inplace=False))
        cnn.add_module("pooling1", nn.MaxPool2d(2, 2))
        conv_relu(2, batch_norm=True)
        cnn.add_module("dropout2", nn.Dropout2d(p=0.2, inplace=False))
        conv_relu(3)
        cnn.add_module("pooling2", nn.MaxPool2d((2, 2), (2, 1), (0, 1)))
        conv_relu(4, batch_norm=True)
        conv_relu(5)
        cnn.add_module("pooling3", nn.MaxPool2d((2, 2), (2, 1), (0, 1)))
        conv_relu(6, batch_norm=True)

        self.cnn = cnn
        self.rnn = nn.Sequential(
            BidirectionalLSTM(512, hidden_size, hidden_size),
            BidirectionalLSTM(hidden_size, hidden_size, num_classes),
        )

    def forward(self, tensor):
        conv = self.cnn(tensor)
        _, _, height, _ = conv.size()
        assert height == 1, "the height of conv must be 1"
        conv = conv.squeeze(2)
        conv = conv.permute(2, 0, 1)
        return self.rnn(conv)

