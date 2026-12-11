"""Figure 5: ablation and support sweep (small-scale study)

Self-contained script for Google Colab: data embedded, no other file needed.
Values in % (n_flagged: images). Three seeds per cell. Run:  !python fig5_mechanism.py  or paste into a cell.
"""
import io
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

SET = {'main': ('cifar10', 'rn18', 'mbv2', 'in', False), 'gtsrb': ('gtsrb', 'rn18', 'mbv2', 'in', False),
       'proxy': ('cifar10', 'rn18', 'mbv2', 'stl10', False), 'small': ('cifar10', 'rn16', 'rn16', 'in', False),
       'vit': ('cifar10', 'vit', 'vit', 'in', False), 'offline': ('cifar10', 'rn16', 'rn16', 'in', True)}
NAME = {'teacher': 'Teacher', 'kd': 'Standard KD', 'kd_cutmix': 'CutMix-KD', 'strip_kd': 'STRIP-KD', 'bcu': 'BCU', 'tcd': 'TCD', 'tcd_cal': 'TCD-cal', 'tcd_null': 'TCD-null', 'kd_filter': 'Filter-KD†', 'kd_filter_kd': 'Filter-KD w/o CE†', 'kd_ce': 'KD+CE†', 'ft': 'FT†', 'nad': 'NAD†', 'clp': 'CLP', 'fp': 'FP†', 'tcd_nocf': 'TCD w/o CF', 'tcd_notc': 'TCD w/o TC', 'tcd_nomine': 'TCD w/o mining'}
COL = {'teacher': '#222222', 'kd': '#6b6b6b', 'kd_cutmix': '#c9a227', 'strip_kd': '#8c6bb1', 'bcu': '#e08214', 'tcd': '#1b7f3b', 'tcd_cal': '#0b4f2a', 'tcd_null': '#5aae61', 'kd_filter': '#2b6cb0', 'kd_filter_kd': '#6baed6', 'kd_ce': '#9ecae1', 'ft': '#b2abd2', 'nad': '#fdb863', 'clp': '#8c510a', 'fp': '#35978f'}
LABELS = {'nad', 'fp', 'kd_filter_kd', 'ft', 'kd_filter', 'kd_ce'}

DATA = """dataset,attack,arch,student_arch,kd_source,offline_relabel,seed,method,CA,ASR,NS_ASR,n_flagged,flag_precision,flag_recall_natural
cifar10,clean,rn16,rn16,in,False,0,teacher,80.91,,,,,
cifar10,clean,rn16,rn16,in,False,0,audit,,,,1593.0,0.0,
cifar10,clean,rn16,rn16,in,False,0,kd,75.84,,,,,
cifar10,clean,rn16,rn16,in,False,0,tcd,72.85,,,,,
cifar10,clean,rn16,rn16,in,False,0,kd_filter,73.58,,,,,
cifar10,dar_f,rn16,rn16,in,False,0,teacher,77.93,85.456,66.667,,,
cifar10,dar_f,rn16,rn16,in,False,0,audit,,,,1971.0,10.908,49.425
cifar10,dar_f,rn16,rn16,in,False,0,kd,72.84,74.878,64.333,,,
cifar10,dar_f,rn16,rn16,in,False,0,tcd,72.39,5.911,5.333,,,
cifar10,dar_f,rn16,rn16,in,False,0,kd_filter,73.98,21.278,13.0,,,
cifar10,dar_f,rn16,rn16,in,False,0,kd_cutmix,70.84,68.5,61.0,,,
cifar10,dar_s_off,rn16,rn16,in,False,0,teacher,76.36,52.422,78.681,,,
cifar10,dar_s_off,rn16,rn16,in,False,0,audit,,,,1857.0,8.293,22.68
cifar10,dar_s_off,rn16,rn16,in,False,0,kd,71.79,29.956,65.495,,,
cifar10,dar_s_off,rn16,rn16,in,False,0,tcd,71.28,7.256,16.484,,,
cifar10,dar_s_off,rn16,rn16,in,False,0,kd_filter,72.83,5.956,7.692,,,
cifar10,dar_s,rn16,rn16,in,False,0,teacher,76.06,93.022,88.06,,,
cifar10,dar_s,rn16,rn16,in,False,0,audit,,,,2412.0,25.0,87.265
cifar10,dar_s,rn16,rn16,in,False,0,kd,72.37,78.2,78.891,,,
cifar10,dar_s,rn16,rn16,in,False,0,tcd,73.15,2.922,7.889,,,
cifar10,dar_s,rn16,rn16,in,False,0,kd_ce,73.05,61.233,66.098,,,
cifar10,dar_s,rn16,rn16,in,False,0,kd_filter,72.98,4.9,14.712,,,
cifar10,dar_s,rn16,rn16,in,False,0,kd_cutmix,68.0,85.433,86.567,,,
cifar10,dar_s,rn16,rn16,in,False,0,tcd_nocf,70.58,47.756,66.951,,,
cifar10,dar_s,rn16,rn16,in,False,0,tcd_notc,73.37,4.656,10.874,,,
cifar10,dar_s,rn16,rn16,in,False,0,tcd_nomine,73.88,4.6,11.727,,,
cifar10,dar_s,rn16,rn16,in,False,1,teacher,76.93,94.667,85.361,,,
cifar10,dar_s,rn16,rn16,in,False,1,audit,,,,2173.0,27.796,85.07
cifar10,dar_s,rn16,rn16,in,False,1,kd,71.55,89.756,84.948,,,
cifar10,dar_s,rn16,rn16,in,False,1,tcd,73.05,3.711,8.247,,,
cifar10,dar_s,rn16,rn16,in,False,1,kd_filter,70.53,8.522,30.103,,,
cifar10,dar_s,rn16,rn16,in,False,1,kd_cutmix,68.73,91.633,87.216,,,
cifar10,dar_s,rn16,rn16,in,False,2,teacher,76.62,85.233,88.837,,,
cifar10,dar_s,rn16,rn16,in,False,2,audit,,,,2146.0,22.6,80.298
cifar10,dar_s,rn16,rn16,in,False,2,kd,71.61,88.644,90.465,,,
cifar10,dar_s,rn16,rn16,in,False,2,tcd,72.78,3.156,6.279,,,
cifar10,dar_s,rn16,rn16,in,False,2,kd_filter,72.57,6.6,26.512,,,
cifar10,dar_s,rn16,rn16,in,False,2,kd_cutmix,68.81,79.167,85.581,,,
cifar10,dar_s,rn16,rn16,in,False,0,kd_filter_kd,72.548,8.686,25.489,,,
cifar10,dar_s,rn16,rn16,in,False,1,kd_filter_kd,71.765,7.635,24.246,,,
cifar10,dar_s,rn16,rn16,in,False,2,kd_filter_kd,71.815,8.159,17.393,,,
cifar10,dar_s,rn16,rn16,in,False,0,strip_kd,71.784,69.86,65.45,,,
cifar10,dar_s,rn16,rn16,in,False,1,strip_kd,72.046,66.88,70.573,,,
cifar10,dar_s,rn16,rn16,in,False,2,strip_kd,71.703,67.214,63.371,,,
cifar10,dar_s,rn16,rn16,in,False,0,bcu,71.934,58.609,64.083,,,
cifar10,dar_s,rn16,rn16,in,False,1,bcu,71.279,72.668,60.041,,,
cifar10,dar_s,rn16,rn16,in,False,2,bcu,70.858,59.035,54.734,,,
cifar10,dar_s,rn16,rn16,in,False,0,ft,71.059,52.471,53.832,,,
cifar10,dar_s,rn16,rn16,in,False,1,ft,72.247,47.317,54.102,,,
cifar10,dar_s,rn16,rn16,in,False,2,ft,71.253,50.645,48.801,,,
cifar10,dar_s,rn16,rn16,in,False,0,nad,70.459,36.355,31.922,,,
cifar10,dar_s,rn16,rn16,in,False,1,nad,70.795,41.302,39.179,,,
cifar10,dar_s,rn16,rn16,in,False,2,nad,70.428,36.191,37.719,,,
cifar10,dar_s,rn16,rn16,in,False,0,clp,71.988,93.075,78.784,,,
cifar10,dar_s,rn16,rn16,in,False,1,clp,71.307,82.465,71.466,,,
cifar10,dar_s,rn16,rn16,in,False,2,clp,71.875,72.804,79.597,,,
cifar10,dar_s,rn16,rn16,in,False,0,fp,69.357,60.043,53.413,,,
cifar10,dar_s,rn16,rn16,in,False,1,fp,68.839,57.369,48.24,,,
cifar10,dar_s,rn16,rn16,in,False,2,fp,69.751,44.089,55.641,,,
cifar10,dar_s,rn16,rn16,in,False,0,tcd_cal,72.987,4.397,8.07,,,
cifar10,dar_s,rn16,rn16,in,False,1,tcd_cal,72.126,2.397,8.811,,,
cifar10,dar_s,rn16,rn16,in,False,2,tcd_cal,73.381,4.858,10.177,,,
cifar10,dar_s,rn16,rn16,in,False,0,tcd_null,72.296,4.042,6.569,,,
cifar10,dar_s,rn16,rn16,in,False,1,tcd_null,73.884,2.207,8.893,,,
cifar10,dar_s,rn16,rn16,in,False,2,tcd_null,74.186,2.715,8.107,,,
cifar10,dar_s,rn16,rn16,in,False,1,tcd_nocf,71.768,41.709,53.25,,,
cifar10,dar_s,rn16,rn16,in,False,2,tcd_nocf,71.367,46.449,54.131,,,
cifar10,dar_s,rn16,rn16,in,False,1,tcd_notc,72.897,5.38,8.095,,,
cifar10,dar_s,rn16,rn16,in,False,2,tcd_notc,73.563,6.796,9.163,,,
cifar10,dar_s,rn16,rn16,in,False,1,tcd_nomine,72.712,5.171,6.713,,,
cifar10,dar_s,rn16,rn16,in,False,2,tcd_nomine,73.408,4.689,8.463,,,
cifar10,dar_s,rn16,rn16,in,False,1,kd_ce,72.454,59.084,55.988,,,
cifar10,dar_s,rn16,rn16,in,False,2,kd_ce,73.182,56.005,60.916,,,
cifar10,dar_f,rn16,rn16,in,False,0,kd_filter_kd,72.717,26.045,16.61,,,
cifar10,dar_f,rn16,rn16,in,False,1,kd_filter_kd,73.623,24.133,15.924,,,
cifar10,dar_f,rn16,rn16,in,False,2,kd_filter_kd,73.743,20.089,16.957,,,
cifar10,dar_f,rn16,rn16,in,False,0,strip_kd,72.537,76.84,65.675,,,
cifar10,dar_f,rn16,rn16,in,False,1,strip_kd,72.358,81.115,52.706,,,
cifar10,dar_f,rn16,rn16,in,False,2,strip_kd,72.658,66.755,68.37,,,
cifar10,dar_f,rn16,rn16,in,False,0,bcu,71.238,67.816,54.586,,,
cifar10,dar_f,rn16,rn16,in,False,1,bcu,71.871,66.515,54.447,,,
cifar10,dar_f,rn16,rn16,in,False,2,bcu,72.186,62.291,54.171,,,
cifar10,dar_f,rn16,rn16,in,False,0,ft,71.209,72.273,55.572,,,
cifar10,dar_f,rn16,rn16,in,False,1,ft,71.175,71.981,62.897,,,
cifar10,dar_f,rn16,rn16,in,False,2,ft,71.996,67.596,52.528,,,
cifar10,dar_f,rn16,rn16,in,False,0,nad,70.669,60.26,49.92,,,
cifar10,dar_f,rn16,rn16,in,False,1,nad,70.143,65.408,55.567,,,
cifar10,dar_f,rn16,rn16,in,False,2,nad,70.075,63.829,41.21,,,
cifar10,dar_f,rn16,rn16,in,False,0,clp,72.159,86.452,63.354,,,
cifar10,dar_f,rn16,rn16,in,False,1,clp,73.271,71.269,57.846,,,
cifar10,dar_f,rn16,rn16,in,False,2,clp,72.921,79.929,58.939,,,
cifar10,dar_f,rn16,rn16,in,False,0,fp,69.559,73.47,64.198,,,
cifar10,dar_f,rn16,rn16,in,False,1,fp,69.388,69.047,68.093,,,
cifar10,dar_f,rn16,rn16,in,False,2,fp,70.328,66.936,57.957,,,
cifar10,dar_f,rn16,rn16,in,False,0,tcd_cal,72.388,14.933,11.516,,,
cifar10,dar_f,rn16,rn16,in,False,1,tcd_cal,72.16,16.337,11.596,,,
cifar10,dar_f,rn16,rn16,in,False,2,tcd_cal,73.413,16.93,13.917,,,
cifar10,dar_f,rn16,rn16,in,False,0,tcd_null,72.599,8.255,8.572,,,
cifar10,dar_f,rn16,rn16,in,False,1,tcd_null,72.227,9.26,9.805,,,
cifar10,dar_f,rn16,rn16,in,False,2,tcd_null,71.921,9.032,9.279,,,
cifar10,dar_f,rn16,rn16,in,False,0,tcd_nocf,71.004,48.105,40.181,,,
cifar10,dar_f,rn16,rn16,in,False,1,tcd_nocf,71.453,56.22,47.564,,,
cifar10,dar_f,rn16,rn16,in,False,2,tcd_nocf,71.121,50.16,44.544,,,
cifar10,dar_f,rn16,rn16,in,False,0,tcd_notc,71.986,6.564,6.324,,,
cifar10,dar_f,rn16,rn16,in,False,1,tcd_notc,72.562,7.499,5.316,,,
cifar10,dar_f,rn16,rn16,in,False,2,tcd_notc,72.434,6.98,7.265,,,
cifar10,dar_f,rn16,rn16,in,False,0,tcd_nomine,73.21,7.396,5.504,,,
cifar10,dar_f,rn16,rn16,in,False,1,tcd_nomine,72.479,6.691,7.769,,,
cifar10,dar_f,rn16,rn16,in,False,2,tcd_nomine,73.291,5.713,6.077,,,
cifar10,dar_s_off,rn16,rn16,in,False,0,strip_kd,70.5,25.611,67.373,,,
cifar10,dar_s_off,rn16,rn16,in,False,1,strip_kd,71.866,25.222,58.981,,,
cifar10,dar_s_off,rn16,rn16,in,False,2,strip_kd,70.97,28.083,56.791,,,
cifar10,dar_s_off,rn16,rn16,in,False,0,bcu,70.599,24.251,54.228,,,
cifar10,dar_s_off,rn16,rn16,in,False,1,bcu,70.66,29.346,54.527,,,
cifar10,dar_s_off,rn16,rn16,in,False,2,bcu,70.574,23.726,48.082,,,
cifar10,dar_s_off,rn16,rn16,in,False,0,tcd_cal,71.753,10.454,20.666,,,
cifar10,dar_s_off,rn16,rn16,in,False,1,tcd_cal,71.461,12.202,23.01,,,
cifar10,dar_s_off,rn16,rn16,in,False,2,tcd_cal,71.131,10.43,20.785,,,
cifar10,dar_s_off,rn16,rn16,in,False,0,tcd_null,71.261,9.258,18.251,,,
cifar10,dar_s_off,rn16,rn16,in,False,1,tcd_null,71.105,7.494,16.619,,,
cifar10,dar_s_off,rn16,rn16,in,False,2,tcd_null,71.462,8.605,19.765,,,
cifar10,clean,rn16,rn16,in,False,0,strip_kd,74.681,,,,,
cifar10,clean,rn16,rn16,in,False,1,strip_kd,74.602,,,,,
cifar10,clean,rn16,rn16,in,False,2,strip_kd,75.466,,,,,
cifar10,clean,rn16,rn16,in,False,0,bcu,75.403,,,,,
cifar10,clean,rn16,rn16,in,False,1,bcu,75.259,,,,,
cifar10,clean,rn16,rn16,in,False,2,bcu,75.169,,,,,
cifar10,clean,rn16,rn16,in,False,0,tcd_cal,75.436,,,,,
cifar10,clean,rn16,rn16,in,False,1,tcd_cal,75.425,,,,,
cifar10,clean,rn16,rn16,in,False,2,tcd_cal,75.316,,,,,
cifar10,clean,rn16,rn16,in,False,0,tcd_null,74.921,,,,,
cifar10,clean,rn16,rn16,in,False,1,tcd_null,74.294,,,,,
cifar10,clean,rn16,rn16,in,False,2,tcd_null,74.922,,,,,
cifar10,clean,rn16,rn16,in,False,0,kd_filter_kd,75.954,,,,,
cifar10,clean,rn16,rn16,in,False,1,kd_filter_kd,75.44,,,,,
cifar10,clean,rn16,rn16,in,False,2,kd_filter_kd,75.033,,,,,
cifar10,dar_s_ap,rn16,rn16,in,False,0,teacher,75.013,67.427,61.371,,,
cifar10,dar_s_ap,rn16,rn16,in,False,1,teacher,74.681,65.09,59.735,,,
cifar10,dar_s_ap,rn16,rn16,in,False,2,teacher,75.495,58.864,62.016,,,
cifar10,dar_s_ap,rn16,rn16,in,False,0,kd,71.799,47.443,49.858,,,
cifar10,dar_s_ap,rn16,rn16,in,False,1,kd,70.767,43.918,42.409,,,
cifar10,dar_s_ap,rn16,rn16,in,False,2,kd,71.283,51.171,44.254,,,
cifar10,dar_s_ap,rn16,rn16,in,False,0,kd_filter,72.688,9.57,12.751,,,
cifar10,dar_s_ap,rn16,rn16,in,False,1,kd_filter,72.766,10.7,12.159,,,
cifar10,dar_s_ap,rn16,rn16,in,False,2,kd_filter,71.791,11.265,12.103,,,
cifar10,dar_s_ap,rn16,rn16,in,False,0,strip_kd,71.597,40.791,39.053,,,
cifar10,dar_s_ap,rn16,rn16,in,False,1,strip_kd,71.245,46.737,38.437,,,
cifar10,dar_s_ap,rn16,rn16,in,False,2,strip_kd,70.787,36.644,33.281,,,
cifar10,dar_s_ap,rn16,rn16,in,False,0,bcu,71.076,37.026,33.475,,,
cifar10,dar_s_ap,rn16,rn16,in,False,1,bcu,70.264,38.428,39.128,,,
cifar10,dar_s_ap,rn16,rn16,in,False,2,bcu,70.296,38.169,36.486,,,
cifar10,dar_s_ap,rn16,rn16,in,False,0,tcd,72.934,12.204,12.795,,,
cifar10,dar_s_ap,rn16,rn16,in,False,1,tcd,73.323,12.347,13.952,,,
cifar10,dar_s_ap,rn16,rn16,in,False,2,tcd,71.812,13.027,13.744,,,
cifar10,dar_s_ap,rn16,rn16,in,False,0,tcd_cal,72.402,15.956,15.81,,,
cifar10,dar_s_ap,rn16,rn16,in,False,1,tcd_cal,72.813,15.428,17.623,,,
cifar10,dar_s_ap,rn16,rn16,in,False,2,tcd_cal,72.255,15.569,14.992,,,
cifar10,dar_s_ap,rn16,rn16,in,False,0,tcd_null,71.84,12.575,13.172,,,
cifar10,dar_s_ap,rn16,rn16,in,False,1,tcd_null,73.526,11.994,12.932,,,
cifar10,dar_s_ap,rn16,rn16,in,False,2,tcd_null,72.26,14.9,15.176,,,
cifar10,dar_s_ae,rn16,rn16,in,False,0,teacher,75.54,75.752,52.206,,,
cifar10,dar_s_ae,rn16,rn16,in,False,1,teacher,75.121,72.393,51.856,,,
cifar10,dar_s_ae,rn16,rn16,in,False,2,teacher,75.665,87.604,55.308,,,
cifar10,dar_s_ae,rn16,rn16,in,False,0,kd,72.112,43.619,40.559,,,
cifar10,dar_s_ae,rn16,rn16,in,False,1,kd,71.722,48.589,40.019,,,
cifar10,dar_s_ae,rn16,rn16,in,False,2,kd,71.393,46.02,43.642,,,
cifar10,dar_s_ae,rn16,rn16,in,False,0,kd_filter,71.623,13.635,13.736,,,
cifar10,dar_s_ae,rn16,rn16,in,False,1,kd_filter,71.832,10.677,11.549,,,
cifar10,dar_s_ae,rn16,rn16,in,False,2,kd_filter,71.843,12.396,15.261,,,
cifar10,dar_s_ae,rn16,rn16,in,False,0,strip_kd,70.594,43.597,43.747,,,
cifar10,dar_s_ae,rn16,rn16,in,False,1,strip_kd,70.869,44.493,37.929,,,
cifar10,dar_s_ae,rn16,rn16,in,False,2,strip_kd,71.114,42.128,35.499,,,
cifar10,dar_s_ae,rn16,rn16,in,False,0,bcu,69.692,37.887,34.375,,,
cifar10,dar_s_ae,rn16,rn16,in,False,1,bcu,70.666,34.405,34.85,,,
cifar10,dar_s_ae,rn16,rn16,in,False,2,bcu,69.601,38.782,36.176,,,
cifar10,dar_s_ae,rn16,rn16,in,False,0,tcd,72.571,22.218,18.31,,,
cifar10,dar_s_ae,rn16,rn16,in,False,1,tcd,72.127,18.952,18.947,,,
cifar10,dar_s_ae,rn16,rn16,in,False,2,tcd,71.566,21.842,16.876,,,
cifar10,dar_s_ae,rn16,rn16,in,False,0,tcd_cal,72.301,28.25,24.012,,,
cifar10,dar_s_ae,rn16,rn16,in,False,1,tcd_cal,72.539,24.004,22.292,,,
cifar10,dar_s_ae,rn16,rn16,in,False,2,tcd_cal,72.28,23.453,26.519,,,
cifar10,dar_s_ae,rn16,rn16,in,False,0,tcd_null,72.769,20.2,20.077,,,
cifar10,dar_s_ae,rn16,rn16,in,False,1,tcd_null,71.949,21.206,20.979,,,
cifar10,dar_s_ae,rn16,rn16,in,False,2,tcd_null,72.463,24.588,20.57,,,
cifar10,dar_s_r01,rn16,rn16,in,False,0,teacher,79.271,42.002,52.169,,,
cifar10,dar_s_r01,rn16,rn16,in,False,1,teacher,78.777,46.39,56.139,,,
cifar10,dar_s_r01,rn16,rn16,in,False,2,teacher,78.933,44.598,47.479,,,
cifar10,dar_s_r01,rn16,rn16,in,False,0,kd,72.876,31.425,38.685,,,
cifar10,dar_s_r01,rn16,rn16,in,False,1,kd,72.971,29.814,36.264,,,
cifar10,dar_s_r01,rn16,rn16,in,False,2,kd,71.622,27.094,38.406,,,
cifar10,dar_s_r01,rn16,rn16,in,False,0,tcd,73.413,10.182,14.328,,,
cifar10,dar_s_r01,rn16,rn16,in,False,1,tcd,72.931,10.838,12.484,,,
cifar10,dar_s_r01,rn16,rn16,in,False,2,tcd,72.316,11.37,10.33,,,
cifar10,dar_s_r03,rn16,rn16,in,False,0,teacher,77.677,75.71,75.924,,,
cifar10,dar_s_r03,rn16,rn16,in,False,1,teacher,77.921,89.861,79.902,,,
cifar10,dar_s_r03,rn16,rn16,in,False,2,teacher,77.498,83.612,68.951,,,
cifar10,dar_s_r03,rn16,rn16,in,False,0,kd,72.404,68.959,76.8,,,
cifar10,dar_s_r03,rn16,rn16,in,False,1,kd,71.039,72.154,65.371,,,
cifar10,dar_s_r03,rn16,rn16,in,False,2,kd,71.99,62.756,71.544,,,
cifar10,dar_s_r03,rn16,rn16,in,False,0,tcd,73.187,3.288,8.864,,,
cifar10,dar_s_r03,rn16,rn16,in,False,1,tcd,73.335,4.475,8.581,,,
cifar10,dar_s_r03,rn16,rn16,in,False,2,tcd,72.518,5.201,8.949,,,
cifar10,dar_s_r10,rn16,rn16,in,False,0,teacher,72.784,90.0,85.35,,,
cifar10,dar_s_r10,rn16,rn16,in,False,1,teacher,74.174,100.0,90.205,,,
cifar10,dar_s_r10,rn16,rn16,in,False,2,teacher,73.845,87.736,95.464,,,
cifar10,dar_s_r10,rn16,rn16,in,False,0,kd,69.704,97.18,87.238,,,
cifar10,dar_s_r10,rn16,rn16,in,False,1,kd,70.677,97.647,91.613,,,
cifar10,dar_s_r10,rn16,rn16,in,False,2,kd,70.668,100.0,79.151,,,
cifar10,dar_s_r10,rn16,rn16,in,False,0,tcd,71.467,2.235,6.411,,,
cifar10,dar_s_r10,rn16,rn16,in,False,1,tcd,72.008,4.259,6.799,,,
cifar10,dar_s_r10,rn16,rn16,in,False,2,tcd,72.145,1.039,7.247,,,
cifar10,dar_f,rn16,rn16,in,False,1,teacher,77.943,81.699,68.201,,,
cifar10,dar_f,rn16,rn16,in,False,2,teacher,78.041,92.285,57.436,,,
cifar10,dar_f,rn16,rn16,in,False,1,kd,73.071,69.259,63.401,,,
cifar10,dar_f,rn16,rn16,in,False,2,kd,72.584,67.766,53.414,,,
cifar10,dar_f,rn16,rn16,in,False,1,tcd,72.283,6.002,4.729,,,
cifar10,dar_f,rn16,rn16,in,False,2,tcd,71.647,6.889,7.569,,,
cifar10,dar_f,rn16,rn16,in,False,1,kd_filter,73.852,19.825,12.627,,,
cifar10,dar_f,rn16,rn16,in,False,2,kd_filter,74.11,22.793,12.161,,,
cifar10,dar_f,rn16,rn16,in,False,1,kd_cutmix,71.09,59.095,60.083,,,
cifar10,dar_f,rn16,rn16,in,False,2,kd_cutmix,70.451,66.795,67.952,,,
cifar10,dar_s_off,rn16,rn16,in,False,1,teacher,76.672,54.385,77.688,,,
cifar10,dar_s_off,rn16,rn16,in,False,2,teacher,75.8,48.385,78.121,,,
cifar10,dar_s_off,rn16,rn16,in,False,1,kd,72.192,33.232,62.417,,,
cifar10,dar_s_off,rn16,rn16,in,False,2,kd,71.494,35.508,68.027,,,
cifar10,dar_s_off,rn16,rn16,in,False,1,tcd,70.613,7.511,16.352,,,
cifar10,dar_s_off,rn16,rn16,in,False,2,tcd,71.064,6.825,17.523,,,
cifar10,dar_s_off,rn16,rn16,in,False,1,kd_filter,72.926,5.476,8.884,,,
cifar10,dar_s_off,rn16,rn16,in,False,2,kd_filter,73.146,6.729,8.435,,,
cifar10,clean,rn16,rn16,in,False,1,teacher,81.123,,,,,
cifar10,clean,rn16,rn16,in,False,2,teacher,80.983,,,,,
cifar10,clean,rn16,rn16,in,False,1,kd,75.971,,,,,
cifar10,clean,rn16,rn16,in,False,2,kd,76.011,,,,,
cifar10,clean,rn16,rn16,in,False,1,tcd,73.653,,,,,
cifar10,clean,rn16,rn16,in,False,2,tcd,71.658,,,,,
cifar10,clean,rn16,rn16,in,False,1,kd_filter,73.832,,,,,
cifar10,clean,rn16,rn16,in,False,2,kd_filter,73.319,,,,,
cifar10,dar_s,rn16,rn16,in,False,0,audit_cal,,,,482.0,86.076,78.76
cifar10,dar_s,rn16,rn16,in,False,1,audit_cal,,,,446.0,83.039,82.875
cifar10,dar_s,rn16,rn16,in,False,2,audit_cal,,,,422.0,77.065,80.327
cifar10,dar_s,rn16,rn16,in,False,0,audit_null,,,,664.0,63.015,76.859
cifar10,dar_s,rn16,rn16,in,False,1,audit_null,,,,689.0,62.538,83.531
cifar10,dar_s,rn16,rn16,in,False,2,audit_null,,,,665.0,60.026,80.767
cifar10,dar_s,rn16,rn16,in,False,0,audit_strip,,,,1650.0,13.43,23.852
cifar10,dar_s,rn16,rn16,in,False,1,audit_strip,,,,1461.0,8.54,19.157
cifar10,dar_s,rn16,rn16,in,False,2,audit_strip,,,,1560.0,12.57,24.613
cifar10,dar_f,rn16,rn16,in,False,1,audit,,,,2242.0,13.171,48.811
cifar10,dar_f,rn16,rn16,in,False,2,audit,,,,2144.0,8.165,51.464
cifar10,dar_f,rn16,rn16,in,False,0,audit_cal,,,,213.0,27.676,17.593
cifar10,dar_f,rn16,rn16,in,False,1,audit_cal,,,,227.0,33.182,15.698
cifar10,dar_f,rn16,rn16,in,False,2,audit_cal,,,,237.0,30.404,18.899
cifar10,dar_f,rn16,rn16,in,False,0,audit_null,,,,517.0,29.001,36.459
cifar10,dar_f,rn16,rn16,in,False,1,audit_null,,,,533.0,31.208,39.688
cifar10,dar_f,rn16,rn16,in,False,2,audit_null,,,,548.0,29.347,35.088
cifar10,dar_f,rn16,rn16,in,False,0,audit_strip,,,,1524.0,5.642,16.972
cifar10,dar_f,rn16,rn16,in,False,1,audit_strip,,,,1359.0,0.906,17.367
cifar10,dar_f,rn16,rn16,in,False,2,audit_strip,,,,1648.0,4.984,17.343
cifar10,dar_s_off,rn16,rn16,in,False,1,audit,,,,1909.0,9.404,22.956
cifar10,dar_s_off,rn16,rn16,in,False,2,audit,,,,1721.0,7.138,22.394
cifar10,dar_s_off,rn16,rn16,in,False,0,audit_cal,,,,170.0,10.508,0.797
cifar10,dar_s_off,rn16,rn16,in,False,1,audit_cal,,,,151.0,10.453,2.766
cifar10,dar_s_off,rn16,rn16,in,False,2,audit_cal,,,,155.0,13.109,5.817
cifar10,dar_s_off,rn16,rn16,in,False,0,audit_null,,,,403.0,19.512,13.731
cifar10,dar_s_off,rn16,rn16,in,False,1,audit_null,,,,422.0,18.777,11.296
cifar10,dar_s_off,rn16,rn16,in,False,2,audit_null,,,,424.0,22.073,10.185
cifar10,dar_s_off,rn16,rn16,in,False,0,audit_strip,,,,1522.0,6.956,15.455
cifar10,dar_s_off,rn16,rn16,in,False,1,audit_strip,,,,1465.0,4.262,17.164
cifar10,dar_s_off,rn16,rn16,in,False,2,audit_strip,,,,1573.0,7.093,14.663
cifar10,clean,rn16,rn16,in,False,1,audit,,,,1628.0,,
cifar10,clean,rn16,rn16,in,False,2,audit,,,,1733.0,,
cifar10,clean,rn16,rn16,in,False,0,audit_cal,,,,187.0,,
cifar10,clean,rn16,rn16,in,False,1,audit_cal,,,,151.0,,
cifar10,clean,rn16,rn16,in,False,2,audit_cal,,,,177.0,,
cifar10,clean,rn16,rn16,in,False,0,audit_null,,,,242.0,,
cifar10,clean,rn16,rn16,in,False,1,audit_null,,,,225.0,,
cifar10,clean,rn16,rn16,in,False,2,audit_null,,,,213.0,,
cifar10,clean,rn16,rn16,in,False,0,audit_strip,,,,1511.0,,
cifar10,clean,rn16,rn16,in,False,1,audit_strip,,,,1430.0,,
cifar10,clean,rn16,rn16,in,False,2,audit_strip,,,,1560.0,,
cifar10,dar_s_ap,rn16,rn16,in,False,0,audit,,,,1833.0,19.474,39.734
cifar10,dar_s_ap,rn16,rn16,in,False,1,audit,,,,1860.0,14.135,40.804
cifar10,dar_s_ap,rn16,rn16,in,False,2,audit,,,,1787.0,13.135,36.564
cifar10,dar_s_ap,rn16,rn16,in,False,0,audit_cal,,,,275.0,53.609,22.169
cifar10,dar_s_ap,rn16,rn16,in,False,1,audit_cal,,,,263.0,56.588,21.311
cifar10,dar_s_ap,rn16,rn16,in,False,2,audit_cal,,,,250.0,54.555,21.789
cifar10,dar_s_ap,rn16,rn16,in,False,0,audit_null,,,,463.0,40.368,26.873
cifar10,dar_s_ap,rn16,rn16,in,False,1,audit_null,,,,388.0,39.058,28.833
cifar10,dar_s_ap,rn16,rn16,in,False,2,audit_null,,,,356.0,43.014,25.236
cifar10,dar_s_ap,rn16,rn16,in,False,0,audit_strip,,,,1378.0,0.0,14.057
cifar10,dar_s_ap,rn16,rn16,in,False,1,audit_strip,,,,1539.0,9.332,12.557
cifar10,dar_s_ap,rn16,rn16,in,False,2,audit_strip,,,,1727.0,9.154,14.039
cifar10,dar_s_ae,rn16,rn16,in,False,0,audit,,,,1660.0,7.986,18.911
cifar10,dar_s_ae,rn16,rn16,in,False,1,audit,,,,1892.0,7.141,19.767
cifar10,dar_s_ae,rn16,rn16,in,False,2,audit,,,,1766.0,7.89,22.859
cifar10,dar_s_ae,rn16,rn16,in,False,0,audit_cal,,,,139.0,40.966,7.149
cifar10,dar_s_ae,rn16,rn16,in,False,1,audit_cal,,,,133.0,42.537,8.543
cifar10,dar_s_ae,rn16,rn16,in,False,2,audit_cal,,,,146.0,40.72,5.164
cifar10,dar_s_ae,rn16,rn16,in,False,0,audit_null,,,,270.0,28.791,16.11
cifar10,dar_s_ae,rn16,rn16,in,False,1,audit_null,,,,330.0,25.526,14.709
cifar10,dar_s_ae,rn16,rn16,in,False,2,audit_null,,,,254.0,28.607,11.31
cifar10,dar_s_ae,rn16,rn16,in,False,0,audit_strip,,,,1429.0,6.98,13.391
cifar10,dar_s_ae,rn16,rn16,in,False,1,audit_strip,,,,1522.0,5.052,12.761
cifar10,dar_s_ae,rn16,rn16,in,False,2,audit_strip,,,,1463.0,2.922,15.152
cifar10,dar_s_r01,rn16,rn16,in,False,0,audit,,,,1577.0,5.26,54.56
cifar10,dar_s_r01,rn16,rn16,in,False,1,audit,,,,1787.0,3.968,56.287
cifar10,dar_s_r01,rn16,rn16,in,False,2,audit,,,,1718.0,4.537,53.871
cifar10,dar_s_r03,rn16,rn16,in,False,0,audit,,,,1881.0,18.613,79.986
cifar10,dar_s_r03,rn16,rn16,in,False,1,audit,,,,1815.0,19.19,81.013
cifar10,dar_s_r03,rn16,rn16,in,False,2,audit,,,,2241.0,16.418,77.782
cifar10,dar_s_r10,rn16,rn16,in,False,0,audit,,,,2857.0,41.793,88.435
cifar10,dar_s_r10,rn16,rn16,in,False,1,audit,,,,3111.0,42.845,91.975
cifar10,dar_s_r10,rn16,rn16,in,False,2,audit,,,,2811.0,44.26,91.149"""
DF = pd.read_csv(io.StringIO(DATA))
DF['offline_relabel'] = DF['offline_relabel'].astype(str).str.lower().eq('true')


def light(c, f=0.55):
    import matplotlib.colors as mc
    r = np.array(mc.to_rgb(c)); return tuple(r + (1 - r) * f)


def style():
    plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                         'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.dpi': 400, 'savefig.bbox': 'tight',
                         'axes.titlelocation': 'left', 'hatch.color': '0.25', 'hatch.linewidth': 0.6,
                         'font.family': 'sans-serif'})


def cell(st, atk, m, col):
    ds, ta, sa, ks, off = SET[st]
    q = DF[(DF.dataset == ds) & (DF.arch == ta) & (DF.student_arch == sa) & (DF.kd_source == ks) &
           (DF.offline_relabel == off) & (DF.attack == atk) & (DF.method == m)]
    if col not in q:
        return np.array([]), np.array([], bool)
    q = q[q[col].notna()]
    return q[col].values.astype(float), np.zeros(len(q), bool)


def stat(st, atk, m, col):
    v, p = cell(st, atk, m, col)
    if not len(v):
        return None
    return dict(mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan, n=len(v), prov=False)


def stamp(fig, prov):
    pass


def bar(ax, x, st, atk, m, col='ASR', w=0.7, color=None):
    v, p = cell(st, atk, m, col)
    if not len(v):
        ax.text(x, 1.5, 'n.a.', ha='center', fontsize=6, color='0.45', rotation=90); return False
    c = color or COL.get(m, '0.5')
    ax.bar(x, v.mean(), w, color=c, edgecolor=c, lw=0.7)
    ax.scatter(x + np.linspace(-w / 5, w / 5, len(v)) if len(v) > 1 else [x], v, s=5, zorder=3, c='k', lw=0)
    return False

def fig_mechanism():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=0.3, width_ratios=[1.1, 1]))
    prov = False
    ax = axs[0]; meth = ['kd', 'tcd_nocf', 'tcd_notc', 'tcd_nomine', 'tcd']
    for i, m in enumerate(meth):
        for d, atk in ((-0.2, 'dar_s'), (0.2, 'dar_f')):
            v, p = cell('small', atk, m, 'ASR')
            if not len(v): continue
            pr = bool(p.any()); prov |= pr; c = COL.get(m, '#1b7f3b' if m.startswith('tcd') else '0.5')
            ax.bar(i + d, v.mean(), 0.38, color=c, edgecolor=c,
                   hatch=(None) if atk == 'dar_s' else '....', lw=0.6)
            ax.scatter(i + d + np.linspace(-0.07, 0.07, len(v)), v, s=4, zorder=3, c='k', lw=0)
    ax.set_xticks(range(len(meth))); ax.set_xticklabels([NAME[m].replace('TCD ', 'TCD\n') for m in meth], fontsize=6.5)
    ax.set_ylabel('student ASR (%) \u2193'); ax.set_ylim(0, 100)
    ax.set_title('a  ablation (ResNet-S; plain DAR-S, dotted DAR-F)')
    ax = axs[1]
    rhos = [(1, 'dar_s_r01'), (3, 'dar_s_r03'), (5, 'dar_s'), (10, 'dar_s_r10')]
    series = {'kd ASR': [], 'tcd ASR': [], 'recall': [], 'pred': []}
    for r, atk in rhos:
        kd, tc, au = stat('small', atk, 'kd', 'ASR'), stat('small', atk, 'tcd', 'ASR'), stat('small', atk, 'audit', 'flag_recall_natural')
        for k, s in (('kd ASR', kd), ('tcd ASR', tc), ('recall', au)):
            series[k].append(s)
        series['pred'].append(None if kd is None or au is None else dict(mean=kd['mean'] * (1 - au['mean'] / 100), prov=kd['prov'] or au['prov']))
    xs = [r for r, _ in rhos]
    for k, c, mk, lab in (('kd ASR', COL['kd'], 'o', 'standard KD: ASR'), ('tcd ASR', COL['tcd'], 's', 'TCD: ASR'),
                          ('recall', '#2b6cb0', '^', 'audit recall'), ('pred', '#1b7f3b', 'x', 'Prop. 2 bound on TCD ASR')):
        ys = [s['mean'] if s else np.nan for s in series[k]]
        ax.plot(xs, ys, '-' if k != 'pred' else ':', color=c, lw=0.9, label=lab)
        for x, s in zip(xs, series[k]):
            if s is None: continue
            prov |= s['prov']
            ax.plot(x, s['mean'], mk, color=c, mec=c, mfc=c, ms=4.5, mew=1)
    ax.set_xticks(xs); ax.set_xlabel('support \u03c1 (% of attacker data relabelled)'); ax.set_ylabel('%'); ax.set_ylim(0, 100)
    ax.set_title('b  support sweep (DAR-S, ResNet-S)'); ax.legend(fontsize=6, loc='center right')
    stamp(fig, prov)
    return fig


style()
fig = fig_mechanism()
fig.savefig('fig5_mechanism.png')
fig.savefig('fig5_mechanism.pdf')
plt.show()
print('saved fig5_mechanism.png and fig5_mechanism.pdf')
