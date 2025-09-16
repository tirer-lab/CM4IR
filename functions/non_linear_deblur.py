import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import functools
from typing import Optional

class UnetSkipConnectionBlock(nn.Module):
    def __init__(
        self,
        outer_nc,
        inner_nc,
        input_nc=None,
        submodule=None,
        outermost=False,
        innermost=False,
        norm_layer=nn.BatchNorm2d,
        use_dropout=False,
    ):
        super(UnetSkipConnectionBlock, self).__init__()
        self.outermost = outermost
        self.innermost = innermost
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d
        if input_nc is None:
            input_nc = outer_nc
        downconv = nn.Conv2d(input_nc, inner_nc, kernel_size=4, stride=2, padding=1, bias=use_bias)
        downrelu = nn.LeakyReLU(0.2, True)
        downnorm = norm_layer(inner_nc)
        uprelu = nn.ReLU(True)
        upnorm = norm_layer(outer_nc)

        if outermost:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1)
            up = [uprelu, upconv, nn.Tanh()]
            down = [downconv]
            self.down = nn.Sequential(*down)
            self.submodule = submodule
            self.up = nn.Sequential(*up)
        elif innermost:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1, bias=use_bias)
            down = [downrelu, downconv]
            up = [uprelu, upconv, upnorm]
            self.down = nn.Sequential(*down)
            self.up = nn.Sequential(*up)
        else:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1, bias=use_bias)
            down = [downrelu, downconv, downnorm]
            up = [uprelu, upconv, upnorm]
            if use_dropout:
                up += [nn.Dropout(0.5)]

            self.down = nn.Sequential(*down)
            self.submodule = submodule
            self.up = nn.Sequential(*up)

    def forward(self, x, noise):
        if self.outermost:
            return self.up(self.submodule(self.down(x), noise))
        elif self.innermost:  # add skip connections
            if noise is None:
                noise = torch.randn((1, 512, 8, 8)).cuda() * 0.0007
            return torch.cat((self.up(torch.cat((self.down(x), noise), dim=1)), x), dim=1)
        else:
            return torch.cat((self.up(self.submodule(self.down(x), noise)), x), dim=1)
class Identity(nn.Module):
    def forward(self, x):
        return x
def get_norm_layer(norm_type="instance"):
    if norm_type == "batch":
        norm_layer = functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    elif norm_type == "instance":
        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    elif norm_type == "none":
        def norm_layer(x):
            return Identity()
    else:
        raise NotImplementedError(
            f"normalization layer {norm_type}\
                                    is not found"
        )
    return norm_layer

def initialize_weights(net_l, scale=1):
    if not isinstance(net_l, list):
        net_l = [net_l]
    for net in net_l:
        for m in net.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, a=0, mode="fan_in")
                m.weight.data *= scale  # for residual block
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                init.kaiming_normal_(m.weight, a=0, mode="fan_in")
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias.data, 0.0)
class ResidualBlock_noBN(nn.Module):
    def __init__(self, nf=64):
        super(ResidualBlock_noBN, self).__init__()
        self.conv1 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        initialize_weights([self.conv1, self.conv2], 0.1)

    def forward(self, x):
        identity = x
        # out = self.lrelu(self.conv1(x))      
        out = F.relu(self.conv1(x), inplace=False)
        out = self.conv2(out)
        return identity + out

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBlock, self).__init__()
        # Based on state_dict structure, ConvBlock has specific layers
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, bias=True),  # .1
            nn.LeakyReLU(negative_slope=0.1, inplace=True),                                # .2
            nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, bias=True),  # .3
            nn.LeakyReLU(negative_slope=0.1, inplace=True),                                # .4
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=True), # .5
            nn.LeakyReLU(negative_slope=0.1, inplace=True),                                # .6
        )
        
    def forward(self, x):
        return self.conv_block(x)

class KernelExtractor(nn.Module):
    def __init__(self, nf=64):
        super(KernelExtractor, self).__init__()
        
        # Create the exact sequential structure as in the original model
        # Based on the state_dict, we have layers at indices: 1, 4, 7, 10, 13, 16, 19, 20, 21, 22
        self.model = nn.Sequential()
        
        # Index 0: probably LeakyReLU or similar (no weights)
        self.model.add_module('0', nn.LeakyReLU(negative_slope=0.1, inplace=True))
        
        # Index 1: Conv2d 128->64, 7x7 kernel 
        self.model.add_module('1', nn.Conv2d(128, 64, 7, 1, 3, bias=True))
        
        # Index 2, 3: LeakyReLU layers
        self.model.add_module('2', nn.LeakyReLU(negative_slope=0.1, inplace=True))
        self.model.add_module('3', nn.LeakyReLU(negative_slope=0.1, inplace=True))
        
        # Index 4: Conv2d 64->128, 3x3 kernel
        self.model.add_module('4', nn.Conv2d(64, 128, 3, 1, 1, bias=True))
        
        # Index 5, 6: LeakyReLU layers  
        self.model.add_module('5', nn.LeakyReLU(negative_slope=0.1, inplace=True))
        self.model.add_module('6', nn.LeakyReLU(negative_slope=0.1, inplace=True))
        
        # Index 7: Conv2d 128->256, 3x3 kernel
        self.model.add_module('7', nn.Conv2d(128, 256, 3, 1, 1, bias=True))
        
        # Index 8, 9: LeakyReLU layers
        self.model.add_module('8', nn.LeakyReLU(negative_slope=0.1, inplace=True))
        self.model.add_module('9', nn.LeakyReLU(negative_slope=0.1, inplace=True))
        
        # Index 10: Conv2d 256->512, 3x3 kernel
        self.model.add_module('10', nn.Conv2d(256, 512, 3, 1, 1, bias=True))
        
        # Index 11, 12: LeakyReLU layers
        self.model.add_module('11', nn.LeakyReLU(negative_slope=0.1, inplace=True))
        self.model.add_module('12', nn.LeakyReLU(negative_slope=0.1, inplace=True))
        
        # Index 13: Conv2d 512->1024, 3x3 kernel
        self.model.add_module('13', nn.Conv2d(512, 1024, 3, 1, 1, bias=True))
        
        # Index 14, 15: LeakyReLU layers
        self.model.add_module('14', nn.LeakyReLU(negative_slope=0.1, inplace=True))
        self.model.add_module('15', nn.LeakyReLU(negative_slope=0.1, inplace=True))
        
        # Index 16: Conv2d 1024->1024, 3x3 kernel
        self.model.add_module('16', nn.Conv2d(1024, 1024, 3, 1, 1, bias=True))
        
        # Index 17, 18: LeakyReLU layers
        self.model.add_module('17', nn.LeakyReLU(negative_slope=0.1, inplace=True))
        self.model.add_module('18', nn.LeakyReLU(negative_slope=0.1, inplace=True))
        
        # ConvBlocks for indices 19, 20, 21, 22
        self.model.add_module('19', ConvBlock(1024, 1024))
        self.model.add_module('20', ConvBlock(1024, 1024))
        self.model.add_module('21', ConvBlock(1024, 1024))
        self.model.add_module('22', ConvBlock(1024, 1024))
        
        # Final layer: might be index 23 or similar
        self.model.add_module('23', nn.Conv2d(1024, 512, 3, 1, 1, bias=True))
        
    def forward(self, x_sharp, x_blur):
        x = torch.cat([x_sharp, x_blur], dim=1)
        return self.model(x)
class KernelAdapter(nn.Module):
    def __init__(self, opt):
        super(KernelAdapter, self).__init__()
        input_nc = opt["nf"]
        output_nc = opt["nf"]
        ngf = opt["nf"]
        norm_layer = get_norm_layer(opt["Adapter"]["norm"])
        # construct unet structure
        unet_block = UnetSkipConnectionBlock(
            ngf * 8, ngf * 8, input_nc=None, submodule=None, norm_layer=norm_layer, innermost=True
        )
        # gradually reduce the number of filters from ngf * 8 to ngf
        unet_block = UnetSkipConnectionBlock(
            ngf * 4, ngf * 8, input_nc=None, submodule=unet_block, norm_layer=norm_layer
        )
        unet_block = UnetSkipConnectionBlock(
            ngf * 2, ngf * 4, input_nc=None, submodule=unet_block, norm_layer=norm_layer
        )
        unet_block = UnetSkipConnectionBlock(ngf, ngf * 2, input_nc=None, submodule=unet_block, norm_layer=norm_layer)
        self.model = UnetSkipConnectionBlock(
            output_nc, ngf, input_nc=input_nc, submodule=unet_block, outermost=True, norm_layer=norm_layer
        )

    def forward(self, x, k):
        """Standard forward"""
        return self.model(x, k)

class KernelWizard(nn.Module):
    def __init__(self, opt):
        super(KernelWizard, self).__init__()
        lrelu = nn.LeakyReLU(negative_slope=0.1)
        front_RBs = opt["front_RBs"]
        back_RBs = opt["back_RBs"]
        num_image_channels = opt["input_nc"]
        nf = opt["nf"]

        # Features extraction
        resBlock_noBN_f = functools.partial(ResidualBlock_noBN, nf=nf)
        feature_extractor = []

        feature_extractor.append(nn.Conv2d(num_image_channels, nf, 3, 1, 1, bias=True))
        feature_extractor.append(lrelu)
        feature_extractor.append(nn.Conv2d(nf, nf, 3, 2, 1, bias=True))
        feature_extractor.append(lrelu)
        feature_extractor.append(nn.Conv2d(nf, nf, 3, 2, 1, bias=True))
        feature_extractor.append(lrelu)

        for i in range(front_RBs):
            feature_extractor.append(resBlock_noBN_f())

        self.feature_extractor = nn.Sequential(*feature_extractor)

        # Kernel extractor
        self.kernel_extractor = KernelExtractor(opt)

        # kernel adapter
        self.adapter = KernelAdapter(opt)

        # Reconstruction
        recon_trunk = []
        for i in range(back_RBs):
            recon_trunk.append(resBlock_noBN_f())

        # upsampling
        recon_trunk.append(nn.Conv2d(nf, nf * 4, 3, 1, 1, bias=True))
        recon_trunk.append(nn.PixelShuffle(2))
        recon_trunk.append(lrelu)
        recon_trunk.append(nn.Conv2d(nf, 64 * 4, 3, 1, 1, bias=True))
        recon_trunk.append(nn.PixelShuffle(2))
        recon_trunk.append(lrelu)
        recon_trunk.append(nn.Conv2d(64, 64, 3, 1, 1, bias=True))
        recon_trunk.append(lrelu)
        recon_trunk.append(nn.Conv2d(64, num_image_channels, 3, 1, 1, bias=True))

        self.recon_trunk = nn.Sequential(*recon_trunk)

    def adaptKernel(self, x_sharp, kernel):
        B, C, H, W = x_sharp.shape
        base = x_sharp

        x_sharp = self.feature_extractor(x_sharp)

        out = self.adapter(x_sharp, kernel)
        out = self.recon_trunk(out)
        out += base

        return out

    def forward(self, x_sharp, x_blur):
        x_sharp = self.feature_extractor(x_sharp)
        x_blur = self.feature_extractor(x_blur)

        output = self.kernel_extractor(x_sharp, x_blur)
        return output
