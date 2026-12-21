
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

__all__ = [
    'ResNet', 'resnet20', 'resnet20_x2', 'resnet32', 'resnet44',
    'resnet56', 'resnet110', 'resnet120',
    'is_cifar_resnet_dnn_variant', 'cifar_resnet_from_name',
]


def _weights_init(m):
    classname = m.__class__.__name__
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
        init.kaiming_normal_(m.weight)


class LambdaLayer(nn.Module):
    def __init__(self, lambd):
        super(LambdaLayer, self).__init__()
        self.lambd = lambd

    def forward(self, x):
        return self.lambd(x)


# class BasicBlock(nn.Module):
#     expansion = 1

#     def __init__(self, in_planes, planes, stride=1, option='A'):
#         super(BasicBlock, self).__init__()
#         self.conv1 = nn.Conv2d(in_planes,
#                                planes,
#                                kernel_size=3,
#                                stride=stride,
#                                padding=1,
#                                bias=False)
#         self.bn1 = nn.BatchNorm2d(planes)
#         self.relu1 = nn.ReLU(inplace=False)
#         self.conv2 = nn.Conv2d(planes,
#                                planes,
#                                kernel_size=3,
#                                stride=1,
#                                padding=1,
#                                bias=False)
#         self.bn2 = nn.BatchNorm2d(planes)
#         self.skip_add = nn.quantized.FloatFunctional()
#         self.shortcut = nn.Sequential()
#         self.relu2 = nn.ReLU(inplace=False)

#         if stride != 1 or in_planes != planes:
#             if option == 'A':
#                 self.shortcut = LambdaLayer(lambda x: F.pad(
#                     x[:, :, ::2, ::2].contiguous(),
#                     (0, 0, 0, 0, planes // 4, planes // 4), "constant", 0))
#             elif option == 'B':
#                 self.shortcut = nn.Sequential(
#                     nn.Conv2d(in_planes,
#                               self.expansion * planes,
#                               kernel_size=1,
#                               stride=stride,
#                               bias=False),
#                     nn.BatchNorm2d(self.expansion * planes))

#     def forward(self, x):
#         identity = self.shortcut(x)
#         out = self.conv1(x)
#         out = self.bn1(out)
#         out = self.relu1(out)

#         out = self.conv2(out)
#         out = self.bn2(out)
#         out = self.skip_add.add(out, identity)
#         #out += self.shortcut(x)
#         out = self.relu2(out)
#         return out

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, option=' A'):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes,
                               planes,
                               kernel_size=3,
                               stride=stride,
                               padding=1,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu1 = nn.ReLU(inplace=False)  # inplace=False
        self.conv2 = nn.Conv2d(planes,
                               planes,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        
        # self.skip_add = nn.quantized.FloatFunctional()  <-- [삭제] 이 줄을 삭제합니다.
        
        self.shortcut = nn.Sequential()
        self.relu2 = nn.ReLU(inplace=False)  # inplace=False

        if stride != 1 or in_planes != planes:
            if option == 'A':
                self.shortcut = LambdaLayer(lambda x: F.pad(
                    x[:, :, ::2, ::2].contiguous(),
                    (0, 0, 0, 0, planes // 4, planes // 4), "constant", 0))
            elif option == 'B':
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_planes,
                              self.expansion * planes,
                              kernel_size=1,
                              stride=stride,
                              bias=False),
                    nn.BatchNorm2d(self.expansion * planes))

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)

        out = self.conv2(out)
        out = self.bn2(out)
        
        # [수정] FloatFunctional.add를 표준 덧셈으로 변경합니다.
        out = out + identity
        
        out = self.relu2(out)
        return out
        

class ResNet(nn.Module):
    def __init__(
        self,
        block,
        num_blocks,
        num_classes=10,
        option='A',
        base_width=16,
    ):
        super(ResNet, self).__init__()
        if base_width <= 0:
            raise ValueError(
                f"base_width must be positive, got {base_width}"
            )

        self.in_planes = base_width

        self.conv1 = nn.Conv2d(3,
                               base_width,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(base_width)
        self.relu1 = nn.ReLU(inplace=False)
        self.layer1 = self._make_layer(
            block,
            base_width,
            num_blocks[0],
            stride=1,
            option=option,
        )
        self.layer2 = self._make_layer(
            block,
            base_width * 2,
            num_blocks[1],
            stride=2,
            option=option,
        )
        self.layer3 = self._make_layer(
            block,
            base_width * 4,
            num_blocks[2],
            stride=2,
            option=option,
        )
        self.linear = nn.Linear(base_width * 4, num_classes)

        self.apply(_weights_init)

    def _make_layer(self, block, planes, num_blocks, stride, option):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride, option=option))
            self.in_planes = planes * block.expansion

        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, out.size()[3])
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

def resnet20(num_classes=10):
    return ResNet(
        BasicBlock,
        [3, 3, 3],
        num_classes=num_classes,
        option='A',
        base_width=16,
    )


def resnet20_x2(num_classes=10):
    return ResNet(
        BasicBlock,
        [3, 3, 3],
        num_classes=num_classes,
        option='A',
        base_width=32,
    )


def resnet32(num_classes=10):
    return ResNet(
        BasicBlock,
        [5, 5, 5],
        num_classes=num_classes,
        option='A',
        base_width=16,
    )


def resnet44(num_classes=10):
    return ResNet(
        BasicBlock,
        [7, 7, 7],
        num_classes=num_classes,
        option='A',
        base_width=16,
    )


def resnet56(num_classes=10):
    return ResNet(
        BasicBlock,
        [9, 9, 9],
        num_classes=num_classes,
        option='A',
        base_width=16,
    )


def resnet110(num_classes=10):
    return ResNet(
        BasicBlock,
        [18, 18, 18],
        num_classes=num_classes,
        option='A',
        base_width=16,
    )


_CIFAR_RESNET_DNN_FACTORIES = {
    'resnet20': resnet20,
    'resnet20_x2': resnet20_x2,
    'resnet32': resnet32,
    'resnet44': resnet44,
}


def _normalize_cifar_resnet_name(name):
    return str(name).strip().lower().replace('-', '_')


def is_cifar_resnet_dnn_variant(name):
    return (
        _normalize_cifar_resnet_name(name)
        in _CIFAR_RESNET_DNN_FACTORIES
    )


def cifar_resnet_from_name(name, num_classes=10):
    normalized = _normalize_cifar_resnet_name(name)
    try:
        factory = _CIFAR_RESNET_DNN_FACTORIES[normalized]
    except KeyError as exc:
        raise ValueError(f"Unknown CIFAR ResNet DNN model: {name}") from exc
    return factory(num_classes=num_classes)


def test(net):
    import numpy as np
    total_params = 0

    for x in filter(lambda p: p.requires_grad, net.parameters()):
        total_params += np.prod(x.data.numpy().shape)
    print("Total number of params", total_params)
    print(
        "Total layers",
        len(
            list(
                filter(lambda p: p.requires_grad and len(p.data.size()) > 1,
                       net.parameters()))))


if __name__ == "__main__":
    for net_name in __all__:
        if net_name.startswith('resnet'):
            print(net_name)
            test(globals()[net_name]())
            print()
