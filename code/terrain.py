import numpy as np
import rasterio
from rasterio.transform import Affine
from scipy.ndimage import uniform_filter
import geopandas as gpd
import pandas as pd
from pathlib import Path

# 경로 설정
pole_path = '/Users/sonminseon/Downloads/기상청빅콘테스트/01_preprocessed_data/pole_meta/pole_meta_v2.gpkg'
terrain_dir = Path('/Users/sonminseon/Downloads/기상청빅콘테스트/01_preprocessed_data/terrain/')
output_path = '/Users/sonminseon/Downloads/기상청빅콘테스트/01_preprocessed_data/terrain_features.csv'

rasters = [
    'aspect', 'hillshade', 'profile_curvature', 'tangential_curvature',
    'roughness', 'slope', 'tpi', 'tri', 'topidx',
    'solar_spring', 'solar_summer', 'solar_fall', 'solar_winter',
    'flow_accum', 'flow_dir', 'basin', 'stream', 'twi_watershed', 'spi'
]

# pole 불러오기
print("pole 불러오는 중...")
pole = gpd.read_file(pole_path, layer='pole_meta_5179__pole_metadata')
result = pole[['pole_id']].copy()

def get_window_size(resolution, buffer_m):
    """버퍼 크기를 픽셀 윈도우로 변환"""
    pixels = int(np.ceil(buffer_m / resolution))
    return pixels * 2 + 1  # 홀수로 만들기

def extract_focal_stats(src, data, transform, coords, window_size):
    """focal statistics로 버퍼 통계 추출"""
    nodata = src.nodata
    
    # nodata 마스킹
    masked = data.astype(float)
    if nodata is not None:
        masked[masked == nodata] = np.nan
    
    # mean 계산 (nan 무시)
    from scipy.ndimage import generic_filter
    def nanmean(x): return np.nanmean(x)
    def nanmax(x): return np.nanmax(x) if not np.all(np.isnan(x)) else np.nan
    
    mean_arr = generic_filter(masked, nanmean, size=window_size, mode='constant', cval=np.nan)
    max_arr = generic_filter(masked, nanmax, size=window_size, mode='constant', cval=np.nan)
    
    # 포인트에서 값 추출
    rows, cols = rasterio.transform.rowcol(transform, [c[0] for c in coords], [c[1] for c in coords])
    rows = np.clip(rows, 0, data.shape[0]-1)
    cols = np.clip(cols, 0, data.shape[1]-1)
    
    means = mean_arr[rows, cols]
    maxs = max_arr[rows, cols]
    return means, maxs

# pole 좌표
coords = [(geom.x, geom.y) for geom in pole.geometry]

for raster_name in rasters:
    raster_path = terrain_dir / (raster_name + '.tif')
    print(f"{raster_name} 처리 중...")
    
    with rasterio.open(raster_path) as src:
        data = src.read(1)
        transform = src.transform
        resolution = src.res[0]  # 90m
        nodata = src.nodata
        
        # 포인트 값 추출
        point_vals = [v[0] for v in src.sample(coords)]
        if nodata is not None:
            point_vals = [np.nan if v == nodata else v for v in point_vals]
        result[f'{raster_name}_point'] = point_vals
        
        # 90m 윈도우 크기 (90m DEM에서 90m 버퍼 = 3x3)
        win_90 = get_window_size(resolution, 90)
        means_90, maxs_90 = extract_focal_stats(src, data, transform, coords, win_90)
        result[f'{raster_name}_90m_mean'] = means_90
        result[f'{raster_name}_90m_max'] = maxs_90
        
        # 500m 윈도우 크기 (90m DEM에서 500m 버퍼 = 11x11)
        win_500 = get_window_size(resolution, 500)
        means_500, maxs_500 = extract_focal_stats(src, data, transform, coords, win_500)
        result[f'{raster_name}_500m_mean'] = means_500
        result[f'{raster_name}_500m_max'] = maxs_500
        
        print(f"  -> 완료 (윈도우: {win_90}x{win_90}, {win_500}x{win_500})")

result.to_csv(output_path, index=False)
print(f"\n저장 완료! {output_path}")
print(f"shape: {result.shape}")