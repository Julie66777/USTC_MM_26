import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
from skimage import io
import time
import os
from matplotlib import pyplot as plt



## read image
im = io.imread('hw_1/op_1/figs/original.png')
if im.ndim == 3 and im.shape[2] == 4:
    im = im[:, :, :3]

## draw 2 copies of the image
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
fig.subplots_adjust(bottom=0.22)
ax1.imshow(im)
ax1.set_title('Input image')
ax1.axis('off')
himg = ax2.imshow(np.zeros_like(im))
ax2.set_title('Resized Image\nAdjust sliders and click the button')
ax2.axis('off')

slider_col_ax = fig.add_axes([0.15, 0.10, 0.30, 0.03])
slider_row_ax = fig.add_axes([0.15, 0.05, 0.30, 0.03])
slider_col = Slider(slider_col_ax, 'Col scale', 0.5, 2.0, valinit=1.0)
slider_row = Slider(slider_row_ax, 'Row scale', 0.5, 2.0, valinit=1.0)

btn_ax = fig.add_axes([0.60, 0.06, 0.20, 0.06])
btn = Button(btn_ax, 'Seam Carving', color='lightblue', hovercolor='deepskyblue')

def on_click(event):
    h, w = im.shape[:2]
    target_w = max(1, int(w * slider_col.val))
    target_h = max(1, int(h * slider_row.val))
    result = seam_carve_image(im, (target_h, target_w))
    himg.set_data(result)
    himg.set_extent([0, result.shape[1], result.shape[0], 0])
    ax2.set_title(f'Resized Image ({result.shape[0]}x{result.shape[1]})')
    fig.canvas.draw_idle()

btn.on_clicked(on_click)


## TODO: implement function: seam_carve_image

def calc_energy_matrix(im):

    """
    计算整张图像的能量矩阵。
    
    im: 形状为 (h, w, 3) 的 RGB 图像数组
    返回: 形状为 (h, w) 的二维能量矩阵
    """
    h, w, _ = im.shape
    im_float = im.astype(float)
    
    # 边缘填充 (Padding) 
    padded = np.pad(im_float, pad_width=((1, 1), (1, 1), (0, 0)), mode='edge')
    
    # 初始化全图能量矩阵
    total_energy = np.zeros((h, w), dtype=float)
    for c in range(3):
        # 提取当前通道的填充矩阵
        pad_c = padded[:, :, c]
        center = pad_c[1:-1, 1:-1]
        
       
        top    = pad_c[0:-2, 1:-1]   # 对应 (x-1, y)
        bottom = pad_c[2:,   1:-1]   # 对应 (x+1, y)
        left   = pad_c[1:-1, 0:-2]   # 对应 (x, y-1)
        right  = pad_c[1:-1, 2:]     # 对应 (x, y+1)
        
        
        top_left     = pad_c[0:-2, 0:-2] # 对应 (x-1, y-1)
        top_right    = pad_c[0:-2, 2:]   # 对应 (x-1, y+1)
        bottom_left  = pad_c[2:,   0:-2] # 对应 (x+1, y-1)
        bottom_right = pad_c[2:,   2:]   # 对应 (x+1, y+1)
        
        L_c = (
            -6.0 * center
            + 1.0 * (top + bottom + left + right)
            + 0.5 * (top_left + top_right + bottom_left + bottom_right)
        )
        

        total_energy += L_c ** 2
        
    return total_energy
    

#寻找垂直最优接缝
def find_vertical_seam(energy_map):
    h, w = energy_map.shape
    
    M = energy_map.copy()
    backtrack = np.zeros((h, w), dtype=int)
    
    #前向计算 
    for i in range(1, h):
        for j in range(w):
            # 处理左右边界，确定上方三个邻居的搜索范围
            left_col = max(j - 1, 0)
            right_col = min(j + 1, w - 1)
            
            # 获取上方邻居的累积能量
            neighbors = M[i - 1, left_col : right_col + 1]
            min_idx = np.argmin(neighbors)
            
            # 状态转移
            M[i, j] = energy_map[i, j] + neighbors[min_idx]
            
            # 记录回溯路径：相对索引加上 left_col 就是实际的列索引 j
            backtrack[i, j] = left_col + min_idx
            
    # 反向回溯 
    seam = np.zeros(h, dtype=int)
    # 找到最后一行累积能量最小的像素列索引
    j = np.argmin(M[-1])
    seam[-1] = j
    
    # 向上回溯
    for i in range(h - 2, -1, -1):
        j = backtrack[i + 1, j] 
        seam[i] = j
        
    return seam

#寻找水平最优接缝
def find_horizontal_seam(energy_map):
    # 把能量图转置 (行变成列，列变成行)
    transposed_energy = energy_map.T
    
    # 2. 在转置后的图上找“垂直接缝”
    seam = find_vertical_seam(transposed_energy)
    return seam
    

def remove_vertical_seam(im, seam):
    """
    根据给定的垂直接缝，从图像中移除像素。
    
    im: 形状为 (H, W, 3) 的 RGB 图像
    seam: 形状为 (H,) 的一维数组，记录每一行要删除的列索引
    返回: 形状为 (H, W-1, 3) 的新图像
    """
    h, w, c = im.shape
    
    # 创建全为 True 的布尔掩码，形状为 (H, W)
    mask = np.ones((h, w), dtype=bool)
    
    # 将接缝位置设为 False
    # 结合 seam 中的列索引，精准定位每一个要删的像素
    mask[np.arange(h), seam] = False
    
    # 将单通道的 2D 掩码扩展为 3D，匹配 RGB 三个通道
    mask_3D = np.stack([mask] * c, axis=2)
    # 使用布尔索引删除接缝像素，并重塑为新的图像尺寸
    im_resized = im[mask_3D].reshape((h, w - 1, c))
    
    return im_resized


def remove_horizontal_seam(im, seam):
    """
    根据给定的水平接缝，从图像中移除像素。
    
    im: 形状为 (H, W, 3) 的 RGB 图像
    seam: 形状为 (W,) 的一维数组，记录每一列要删除的行索引
    返回: 形状为 (H-1, W, 3) 的新图像
    """
    #空间转置：(H, W, C) -> (W, H, C)
    im_T = np.transpose(im, (1, 0, 2))
    
    #把水平接缝当作垂直接缝来处理
    im_T_resized = remove_vertical_seam(im_T, seam)
    
    # 把图像转置回原来的方向
    im_resized = np.transpose(im_T_resized, (1, 0, 2))
    
    return im_resized

def insert_vertical_seam(im, seam):
    """
    采用双向分裂法在图像中插入单条垂直接缝。
    """
    h, w, c = im.shape
    im_float = im.astype(np.float32)
    out = np.zeros((h, w + 1, c), dtype=np.float32)
    
    row_idx = np.arange(h)
    S = im_float[row_idx, seam]
    
    idx_L = np.maximum(seam - 1, 0)
    L = im_float[row_idx, idx_L]
    
    idx_R = np.minimum(seam + 1, w - 1)
    R = im_float[row_idx, idx_R]
    
    N1 = (L + S) / 2.0
    N2 = (S + R) / 2.0
    
    col_idx_out = np.arange(w + 1)[None, :]  
    col_idx_im  = np.arange(w)[None, :]      
    seam_col    = seam[:, None]              
    
    mask_out_left = col_idx_out < seam_col
    mask_im_left  = col_idx_im < seam_col
    out[mask_out_left] = im_float[mask_im_left]
    
    mask_out_right = col_idx_out > seam_col + 1
    mask_im_right  = col_idx_im > seam_col
    out[mask_out_right] = im_float[mask_im_right]
    
    out[row_idx, seam] = N1
    out[row_idx, seam + 1] = N2
    
    return out.astype(im.dtype)


def add_vertical_seam(im, seams):
    """
    根据给定的多个垂直接缝，在图像中添加像素。
    
    im: 形状为 (H, W, 3) 的 RGB 图像
    seams: list of 形状为 (H,) 的一维数组，每个数组记录一条接缝的列索引
    返回: 形状为 (H, W+len(seams), 3) 的新图像
    """
    out = im.copy()
    
    # 深拷贝一份接缝列表，避免在循环中修改外部传入的原始数据
    current_seams = [np.array(s).copy() for s in seams]
    
    # 逐条插入接缝
    for i in range(len(current_seams)):
        seam = current_seams[i]
        
        # 插入当前接缝
        out = insert_vertical_seam(out, seam)
        
        # 动态修正后续接缝的坐标偏移量
        for j in range(i + 1, len(current_seams)):
            # 找到后续接缝中，位于当前接缝右侧（包含重叠）的像素行
            shift_mask = current_seams[j] >= seam
            # 将这些位置的列坐标向右平移 1，以匹配新图像 out 的坐标系
            current_seams[j][shift_mask] += 1
            
    return out

def add_horizontal_seam(im, seams):
    """
    利用转置技巧，复用 add_vertical_seam 实现水平放大。
    """
    # 图像转置: (H, W, 3) -> (W, H, 3)
    im_T = np.transpose(im, (1, 0, 2))
    
    # 将水平接缝（行坐标）当作垂直接缝（列坐标）插入
    out_T = add_vertical_seam(im_T, seams)
    
    # 图像转置回来
    out = np.transpose(out_T, (1, 0, 2))
    
    return out

def find_k_vertical_seams(im, k):
    """
    通过“虚拟删除”和“坐标追踪矩阵”，寻找用于放大的 K 条最优垂直接缝。
    """
    working_im = im.copy()
    h, w = working_im.shape[:2]
    # 坐标追踪矩阵
    original_indices = np.tile(np.arange(w), (h, 1))
    seams = []
    
    for _ in range(k):
        energy = calc_energy_matrix(working_im)
        current_seam = find_vertical_seam(energy)
        
        # 映射回原图坐标
        original_seam = original_indices[np.arange(h), current_seam]
        seams.append(original_seam.copy())
        
        # 虚拟删除，算法寻找新的低能量区
        working_im = remove_vertical_seam(working_im, current_seam)
        
        # 同步删除坐标追踪矩阵里的标签
        mask = np.ones(original_indices.shape, dtype=bool)
        mask[np.arange(h), current_seam] = False
        original_indices = original_indices[mask].reshape((h, original_indices.shape[1] - 1))
        
    return seams

def find_k_horizontal_seams(im, k):
    """
    辅助函数：利用转置技巧寻找 K 条水平接缝。
    """
    im_T = np.transpose(im, (1, 0, 2))
    seams = find_k_vertical_seams(im_T, k)
    return seams

def seam_carve_image(im, sz):
    """Seam carving to resize image to target size.

    Args:
        im: (h, w, 3) input RGB image (uint8)
        sz: (target_h, target_w) target size

    Returns:
        resized image of shape (target_h, target_w, 3)
    """
 
    t0 = time.time()
    target_h, target_w = sz
    out = im.copy()
    
    h, w, _ = out.shape
    # 计算需要删除的行和列数
    remove_rows = h - target_h
    remove_cols = w - target_w

    if remove_cols >= 0:
        # 缩小宽度：删除列（垂直接缝）
        for _ in range(remove_cols):
            energy = calc_energy_matrix(out)
            seam = find_vertical_seam(energy)
            out = remove_vertical_seam(out, seam)

    if remove_rows >= 0:
        # 缩小高度：删除行（水平接缝）
        for _ in range(remove_rows):
            energy = calc_energy_matrix(out)
            seam = find_horizontal_seam(energy)
            out = remove_horizontal_seam(out, seam)

    # ================= 放大图像 =================
    if remove_cols < 0:
        # 放大宽度：增加列（垂直接缝）
        k = -remove_cols
        k_seams = find_k_vertical_seams(out, k)
        out = add_vertical_seam(out, k_seams)

    if remove_rows < 0:
        # 放大高度：增加行（水平接缝）
        k = -remove_rows
        k_seams = find_k_horizontal_seams(out, k)
        out = add_horizontal_seam(out, k_seams)

    t1 = time.time()
    print(f"Seam carving completed in {t1 - t0:.2f} seconds.")
    print(f"Original size: {im.shape[0]}x{im.shape[1]}, Target size: {target_h}x{target_w}")

    save_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'result'))
    os.makedirs(save_dir, exist_ok=True)
    save_filename = f"seam_carved_{out.shape[0]}x{out.shape[1]}.png"
    save_path = os.path.join(save_dir, save_filename)
    plt.imsave(save_path, out)
    print(f"Resized image saved to: {save_path}")
    print("\n" + "="*50 + "\n")
    return out

plt.show()
