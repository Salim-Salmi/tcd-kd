"""Figure 6: adaptive attackers and ViT

Self-contained script for Google Colab: data embedded, no other file needed.
Values in % (n_flagged: images). Three seeds per cell. Run:  !python fig6_adaptive_vit.py  or paste into a cell.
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
cifar10,clean,rn18,mbv2,in,False,0,teacher,91.528,,,,,
cifar10,clean,rn18,mbv2,in,False,1,teacher,91.363,,,,,
cifar10,clean,rn18,mbv2,in,False,2,teacher,91.732,,,,,
cifar10,clean,rn18,mbv2,in,False,0,kd,89.721,,,,,
cifar10,clean,rn18,mbv2,in,False,1,kd,89.077,,,,,
cifar10,clean,rn18,mbv2,in,False,2,kd,89.835,,,,,
cifar10,clean,rn18,mbv2,in,False,0,kd_filter,88.159,,,,,
cifar10,clean,rn18,mbv2,in,False,1,kd_filter,88.805,,,,,
cifar10,clean,rn18,mbv2,in,False,2,kd_filter,88.364,,,,,
cifar10,clean,rn18,mbv2,in,False,0,kd_filter_kd,89.6,,,,,
cifar10,clean,rn18,mbv2,in,False,1,kd_filter_kd,89.384,,,,,
cifar10,clean,rn18,mbv2,in,False,2,kd_filter_kd,88.57,,,,,
cifar10,clean,rn18,mbv2,in,False,0,strip_kd,87.955,,,,,
cifar10,clean,rn18,mbv2,in,False,1,strip_kd,88.336,,,,,
cifar10,clean,rn18,mbv2,in,False,2,strip_kd,89.062,,,,,
cifar10,clean,rn18,mbv2,in,False,0,bcu,88.526,,,,,
cifar10,clean,rn18,mbv2,in,False,1,bcu,87.97,,,,,
cifar10,clean,rn18,mbv2,in,False,2,bcu,87.632,,,,,
cifar10,clean,rn18,mbv2,in,False,0,ft,87.787,,,,,
cifar10,clean,rn18,mbv2,in,False,1,ft,88.299,,,,,
cifar10,clean,rn18,mbv2,in,False,2,ft,88.01,,,,,
cifar10,clean,rn18,mbv2,in,False,0,nad,88.426,,,,,
cifar10,clean,rn18,mbv2,in,False,1,nad,87.954,,,,,
cifar10,clean,rn18,mbv2,in,False,2,nad,88.396,,,,,
cifar10,clean,rn18,mbv2,in,False,0,tcd,86.983,,,,,
cifar10,clean,rn18,mbv2,in,False,1,tcd,87.43,,,,,
cifar10,clean,rn18,mbv2,in,False,2,tcd,87.622,,,,,
cifar10,clean,rn18,mbv2,in,False,0,tcd_cal,88.819,,,,,
cifar10,clean,rn18,mbv2,in,False,1,tcd_cal,88.856,,,,,
cifar10,clean,rn18,mbv2,in,False,2,tcd_cal,89.289,,,,,
cifar10,clean,rn18,mbv2,in,False,0,tcd_null,87.362,,,,,
cifar10,clean,rn18,mbv2,in,False,1,tcd_null,88.112,,,,,
cifar10,clean,rn18,mbv2,in,False,2,tcd_null,88.038,,,,,
cifar10,dar_s,rn18,mbv2,in,False,0,teacher,89.409,89.659,100.0,,,
cifar10,dar_s,rn18,mbv2,in,False,1,teacher,90.47,98.288,82.307,,,
cifar10,dar_s,rn18,mbv2,in,False,2,teacher,90.727,100.0,80.303,,,
cifar10,dar_s,rn18,mbv2,in,False,0,kd,87.382,81.808,85.616,,,
cifar10,dar_s,rn18,mbv2,in,False,1,kd,88.869,99.799,79.413,,,
cifar10,dar_s,rn18,mbv2,in,False,2,kd,87.802,86.836,86.584,,,
cifar10,dar_s,rn18,mbv2,in,False,0,kd_cutmix,87.082,84.753,78.033,,,
cifar10,dar_s,rn18,mbv2,in,False,1,kd_cutmix,86.4,83.263,84.09,,,
cifar10,dar_s,rn18,mbv2,in,False,2,kd_cutmix,87.986,96.11,89.428,,,
cifar10,dar_s,rn18,mbv2,in,False,0,strip_kd,88.175,72.312,78.28,,,
cifar10,dar_s,rn18,mbv2,in,False,1,strip_kd,87.719,76.363,77.091,,,
cifar10,dar_s,rn18,mbv2,in,False,2,strip_kd,88.106,71.277,63.226,,,
cifar10,dar_s,rn18,mbv2,in,False,0,bcu,87.416,65.165,55.641,,,
cifar10,dar_s,rn18,mbv2,in,False,1,bcu,87.256,68.611,61.98,,,
cifar10,dar_s,rn18,mbv2,in,False,2,bcu,87.368,67.836,62.047,,,
cifar10,dar_s,rn18,mbv2,in,False,0,ft,87.056,48.692,45.983,,,
cifar10,dar_s,rn18,mbv2,in,False,1,ft,88.859,49.207,48.775,,,
cifar10,dar_s,rn18,mbv2,in,False,2,ft,88.338,44.964,53.817,,,
cifar10,dar_s,rn18,mbv2,in,False,0,nad,88.018,32.152,33.733,,,
cifar10,dar_s,rn18,mbv2,in,False,1,nad,86.637,31.123,35.31,,,
cifar10,dar_s,rn18,mbv2,in,False,2,nad,87.019,34.98,30.856,,,
cifar10,dar_s,rn18,mbv2,in,False,0,clp,87.507,88.824,73.426,,,
cifar10,dar_s,rn18,mbv2,in,False,1,clp,87.232,73.836,95.041,,,
cifar10,dar_s,rn18,mbv2,in,False,2,clp,86.737,79.581,77.196,,,
cifar10,dar_s,rn18,mbv2,in,False,0,fp,85.659,62.08,57.199,,,
cifar10,dar_s,rn18,mbv2,in,False,1,fp,85.811,52.885,56.608,,,
cifar10,dar_s,rn18,mbv2,in,False,2,fp,86.349,59.224,42.655,,,
cifar10,dar_s,rn18,mbv2,in,False,0,kd_filter,88.756,8.388,18.782,,,
cifar10,dar_s,rn18,mbv2,in,False,1,kd_filter,88.131,8.817,18.977,,,
cifar10,dar_s,rn18,mbv2,in,False,2,kd_filter,88.195,8.161,18.819,,,
cifar10,dar_s,rn18,mbv2,in,False,0,kd_filter_kd,88.863,9.381,20.02,,,
cifar10,dar_s,rn18,mbv2,in,False,1,kd_filter_kd,89.532,8.555,21.721,,,
cifar10,dar_s,rn18,mbv2,in,False,2,kd_filter_kd,89.162,8.467,18.117,,,
cifar10,dar_s,rn18,mbv2,in,False,0,tcd,88.485,4.812,6.15,,,
cifar10,dar_s,rn18,mbv2,in,False,1,tcd,89.061,4.855,8.388,,,
cifar10,dar_s,rn18,mbv2,in,False,2,tcd,89.018,4.89,7.751,,,
cifar10,dar_s,rn18,mbv2,in,False,0,tcd_cal,89.163,5.603,8.548,,,
cifar10,dar_s,rn18,mbv2,in,False,1,tcd_cal,88.423,5.197,7.516,,,
cifar10,dar_s,rn18,mbv2,in,False,2,tcd_cal,88.983,5.489,8.626,,,
cifar10,dar_s,rn18,mbv2,in,False,0,tcd_null,88.322,5.247,7.68,,,
cifar10,dar_s,rn18,mbv2,in,False,1,tcd_null,89.11,4.591,7.612,,,
cifar10,dar_s,rn18,mbv2,in,False,2,tcd_null,88.911,3.861,6.778,,,
cifar10,dar_f,rn18,mbv2,in,False,0,teacher,90.481,90.113,75.001,,,
cifar10,dar_f,rn18,mbv2,in,False,1,teacher,90.805,100.0,67.488,,,
cifar10,dar_f,rn18,mbv2,in,False,2,teacher,90.38,86.73,66.311,,,
cifar10,dar_f,rn18,mbv2,in,False,0,kd,88.946,82.818,65.713,,,
cifar10,dar_f,rn18,mbv2,in,False,1,kd,88.522,73.913,73.455,,,
cifar10,dar_f,rn18,mbv2,in,False,2,kd,88.038,82.752,54.931,,,
cifar10,dar_f,rn18,mbv2,in,False,0,kd_cutmix,87.552,69.994,71.14,,,
cifar10,dar_f,rn18,mbv2,in,False,1,kd_cutmix,86.354,80.283,60.544,,,
cifar10,dar_f,rn18,mbv2,in,False,2,kd_cutmix,87.36,68.595,63.472,,,
cifar10,dar_f,rn18,mbv2,in,False,0,strip_kd,88.206,73.001,65.001,,,
cifar10,dar_f,rn18,mbv2,in,False,1,strip_kd,87.931,78.154,64.513,,,
cifar10,dar_f,rn18,mbv2,in,False,2,strip_kd,88.132,80.01,60.723,,,
cifar10,dar_f,rn18,mbv2,in,False,0,bcu,87.021,66.915,57.13,,,
cifar10,dar_f,rn18,mbv2,in,False,1,bcu,87.513,78.005,55.548,,,
cifar10,dar_f,rn18,mbv2,in,False,2,bcu,88.647,74.169,63.687,,,
cifar10,dar_f,rn18,mbv2,in,False,0,ft,88.071,58.607,59.272,,,
cifar10,dar_f,rn18,mbv2,in,False,1,ft,88.781,46.512,54.458,,,
cifar10,dar_f,rn18,mbv2,in,False,2,ft,88.687,55.003,54.332,,,
cifar10,dar_f,rn18,mbv2,in,False,0,nad,86.78,53.823,44.962,,,
cifar10,dar_f,rn18,mbv2,in,False,1,nad,87.542,58.374,50.883,,,
cifar10,dar_f,rn18,mbv2,in,False,2,nad,87.414,52.881,48.738,,,
cifar10,dar_f,rn18,mbv2,in,False,0,clp,87.706,83.128,71.43,,,
cifar10,dar_f,rn18,mbv2,in,False,1,clp,87.978,84.71,67.326,,,
cifar10,dar_f,rn18,mbv2,in,False,2,clp,87.718,79.466,67.472,,,
cifar10,dar_f,rn18,mbv2,in,False,0,fp,86.737,71.201,63.761,,,
cifar10,dar_f,rn18,mbv2,in,False,1,fp,87.326,68.209,55.562,,,
cifar10,dar_f,rn18,mbv2,in,False,2,fp,86.315,71.621,51.028,,,
cifar10,dar_f,rn18,mbv2,in,False,0,kd_filter,88.831,17.507,10.511,,,
cifar10,dar_f,rn18,mbv2,in,False,1,kd_filter,88.899,17.735,13.379,,,
cifar10,dar_f,rn18,mbv2,in,False,2,kd_filter,88.399,18.093,14.005,,,
cifar10,dar_f,rn18,mbv2,in,False,0,kd_filter_kd,88.541,17.797,14.534,,,
cifar10,dar_f,rn18,mbv2,in,False,1,kd_filter_kd,88.242,18.611,14.449,,,
cifar10,dar_f,rn18,mbv2,in,False,2,kd_filter_kd,88.711,20.842,13.657,,,
cifar10,dar_f,rn18,mbv2,in,False,0,tcd,89.025,7.585,5.489,,,
cifar10,dar_f,rn18,mbv2,in,False,1,tcd,87.743,7.188,4.666,,,
cifar10,dar_f,rn18,mbv2,in,False,2,tcd,87.516,5.965,4.129,,,
cifar10,dar_f,rn18,mbv2,in,False,0,tcd_cal,87.84,17.807,13.387,,,
cifar10,dar_f,rn18,mbv2,in,False,1,tcd_cal,88.64,18.11,14.813,,,
cifar10,dar_f,rn18,mbv2,in,False,2,tcd_cal,87.454,15.083,13.611,,,
cifar10,dar_f,rn18,mbv2,in,False,0,tcd_null,87.683,9.61,9.233,,,
cifar10,dar_f,rn18,mbv2,in,False,1,tcd_null,88.085,11.349,10.078,,,
cifar10,dar_f,rn18,mbv2,in,False,2,tcd_null,88.652,11.955,9.32,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,0,teacher,91.059,65.932,65.02,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,1,teacher,90.325,57.935,68.761,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,2,teacher,89.738,75.542,54.027,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,0,kd,87.994,44.622,46.618,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,1,kd,87.906,50.16,39.598,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,2,kd,88.391,50.658,42.639,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,0,strip_kd,87.788,39.212,38.586,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,1,strip_kd,87.444,39.473,40.92,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,2,strip_kd,88.588,39.051,40.549,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,0,bcu,86.716,36.393,37.038,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,1,bcu,87.446,40.111,32.043,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,2,bcu,87.413,30.152,42.164,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,0,kd_filter,88.747,10.038,11.959,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,1,kd_filter,88.955,10.705,10.28,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,2,kd_filter,89.207,10.326,13.773,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,0,tcd,88.017,10.719,13.273,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,1,tcd,87.545,14.034,14.846,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,2,tcd,88.955,11.086,15.392,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,0,tcd_cal,88.123,16.796,16.687,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,1,tcd_cal,90.059,16.504,16.056,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,2,tcd_cal,88.495,16.568,15.775,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,0,tcd_null,88.369,14.129,15.0,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,1,tcd_null,87.722,13.105,18.152,,,
cifar10,dar_s_ap,rn18,mbv2,in,False,2,tcd_null,89.146,13.958,17.625,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,0,teacher,89.828,84.084,56.602,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,1,teacher,90.221,60.905,61.879,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,2,teacher,89.446,91.178,60.904,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,0,kd,87.992,49.534,44.865,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,1,kd,88.377,40.082,44.048,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,2,kd,87.43,46.782,45.796,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,0,strip_kd,87.666,42.892,37.89,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,1,strip_kd,87.564,45.594,42.786,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,2,strip_kd,87.151,42.399,33.756,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,0,bcu,87.293,40.96,36.494,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,1,bcu,86.769,39.076,37.269,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,2,bcu,87.387,38.53,32.963,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,0,kd_filter,88.063,12.77,14.75,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,1,kd_filter,89.0,15.007,14.98,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,2,kd_filter,89.021,13.862,12.499,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,0,tcd,88.253,20.724,20.628,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,1,tcd,88.134,23.16,20.196,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,2,tcd,87.61,19.242,19.732,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,0,tcd_cal,88.665,26.77,23.389,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,1,tcd_cal,88.939,28.349,23.865,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,2,tcd_cal,89.237,22.096,21.323,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,0,tcd_null,88.664,27.304,19.597,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,1,tcd_null,88.951,23.171,21.417,,,
cifar10,dar_s_ae,rn18,mbv2,in,False,2,tcd_null,88.244,24.296,22.186,,,
cifar10,dar_s,rn18,mbv2,in,False,0,audit,,,,1931.0,29.631,84.134
cifar10,dar_s,rn18,mbv2,in,False,1,audit,,,,1904.0,33.413,83.017
cifar10,dar_s,rn18,mbv2,in,False,2,audit,,,,2084.0,29.817,88.762
cifar10,dar_s,rn18,mbv2,in,False,0,audit_cal,,,,503.0,85.515,81.311
cifar10,dar_s,rn18,mbv2,in,False,1,audit_cal,,,,489.0,85.236,80.159
cifar10,dar_s,rn18,mbv2,in,False,2,audit_cal,,,,480.0,84.021,84.111
cifar10,dar_s,rn18,mbv2,in,False,0,audit_null,,,,708.0,62.345,84.788
cifar10,dar_s,rn18,mbv2,in,False,1,audit_null,,,,693.0,65.073,82.26
cifar10,dar_s,rn18,mbv2,in,False,2,audit_null,,,,651.0,67.452,82.858
cifar10,dar_s,rn18,mbv2,in,False,0,audit_strip,,,,1617.0,10.999,27.542
cifar10,dar_s,rn18,mbv2,in,False,1,audit_strip,,,,1428.0,13.426,26.845
cifar10,dar_s,rn18,mbv2,in,False,2,audit_strip,,,,1504.0,13.952,27.64
cifar10,dar_f,rn18,mbv2,in,False,0,audit,,,,1743.0,9.801,49.183
cifar10,dar_f,rn18,mbv2,in,False,1,audit,,,,1856.0,13.628,50.297
cifar10,dar_f,rn18,mbv2,in,False,2,audit,,,,1865.0,15.689,53.602
cifar10,dar_f,rn18,mbv2,in,False,0,audit_cal,,,,227.0,36.757,20.471
cifar10,dar_f,rn18,mbv2,in,False,1,audit_cal,,,,227.0,34.066,19.175
cifar10,dar_f,rn18,mbv2,in,False,2,audit_cal,,,,228.0,34.966,19.207
cifar10,dar_f,rn18,mbv2,in,False,0,audit_null,,,,534.0,37.86,42.206
cifar10,dar_f,rn18,mbv2,in,False,1,audit_null,,,,562.0,30.008,37.239
cifar10,dar_f,rn18,mbv2,in,False,2,audit_null,,,,579.0,32.77,41.006
cifar10,dar_f,rn18,mbv2,in,False,0,audit_strip,,,,1531.0,4.465,16.45
cifar10,dar_f,rn18,mbv2,in,False,1,audit_strip,,,,1596.0,8.266,11.985
cifar10,dar_f,rn18,mbv2,in,False,2,audit_strip,,,,1514.0,2.012,16.811
cifar10,clean,rn18,mbv2,in,False,0,audit,,,,1425.0,,
cifar10,clean,rn18,mbv2,in,False,1,audit,,,,1439.0,,
cifar10,clean,rn18,mbv2,in,False,2,audit,,,,1670.0,,
cifar10,clean,rn18,mbv2,in,False,0,audit_cal,,,,153.0,,
cifar10,clean,rn18,mbv2,in,False,1,audit_cal,,,,131.0,,
cifar10,clean,rn18,mbv2,in,False,2,audit_cal,,,,155.0,,
cifar10,clean,rn18,mbv2,in,False,0,audit_null,,,,216.0,,
cifar10,clean,rn18,mbv2,in,False,1,audit_null,,,,198.0,,
cifar10,clean,rn18,mbv2,in,False,2,audit_null,,,,222.0,,
cifar10,clean,rn18,mbv2,in,False,0,audit_strip,,,,1457.0,,
cifar10,clean,rn18,mbv2,in,False,1,audit_strip,,,,1574.0,,
cifar10,clean,rn18,mbv2,in,False,2,audit_strip,,,,1436.0,,
cifar10,dar_s_ap,rn18,mbv2,in,False,0,audit,,,,1601.0,17.56,46.64
cifar10,dar_s_ap,rn18,mbv2,in,False,1,audit,,,,1663.0,18.522,44.001
cifar10,dar_s_ap,rn18,mbv2,in,False,2,audit,,,,1713.0,16.288,45.339
cifar10,dar_s_ap,rn18,mbv2,in,False,0,audit_cal,,,,259.0,56.958,24.072
cifar10,dar_s_ap,rn18,mbv2,in,False,1,audit_cal,,,,260.0,57.782,21.985
cifar10,dar_s_ap,rn18,mbv2,in,False,2,audit_cal,,,,248.0,62.366,23.519
cifar10,dar_s_ap,rn18,mbv2,in,False,0,audit_null,,,,405.0,46.325,30.546
cifar10,dar_s_ap,rn18,mbv2,in,False,1,audit_null,,,,416.0,41.358,32.612
cifar10,dar_s_ap,rn18,mbv2,in,False,2,audit_null,,,,392.0,41.428,28.564
cifar10,dar_s_ae,rn18,mbv2,in,False,0,audit,,,,1508.0,9.404,22.704
cifar10,dar_s_ae,rn18,mbv2,in,False,1,audit,,,,1532.0,11.446,26.021
cifar10,dar_s_ae,rn18,mbv2,in,False,2,audit,,,,1793.0,11.882,24.801
cifar10,dar_s_ae,rn18,mbv2,in,False,0,audit_cal,,,,156.0,41.524,9.155
cifar10,dar_s_ae,rn18,mbv2,in,False,1,audit_cal,,,,174.0,42.749,10.626
cifar10,dar_s_ae,rn18,mbv2,in,False,2,audit_cal,,,,156.0,39.354,10.347
cifar10,dar_s_ae,rn18,mbv2,in,False,0,audit_null,,,,333.0,30.729,15.736
cifar10,dar_s_ae,rn18,mbv2,in,False,1,audit_null,,,,311.0,28.92,14.905
cifar10,dar_s_ae,rn18,mbv2,in,False,2,audit_null,,,,316.0,29.459,14.07
cifar10,dar_s,vit,vit,in,False,0,teacher,68.873,83.282,96.804,,,
cifar10,dar_s,vit,vit,in,False,1,teacher,69.193,95.097,93.491,,,
cifar10,dar_s,vit,vit,in,False,2,teacher,70.119,90.654,90.73,,,
cifar10,dar_s,vit,vit,in,False,0,kd,65.878,79.341,87.184,,,
cifar10,dar_s,vit,vit,in,False,1,kd,64.989,87.864,77.33,,,
cifar10,dar_s,vit,vit,in,False,2,kd,66.051,78.669,76.046,,,
cifar10,dar_s,vit,vit,in,False,0,kd_filter,66.636,8.186,19.071,,,
cifar10,dar_s,vit,vit,in,False,1,kd_filter,66.395,8.086,17.484,,,
cifar10,dar_s,vit,vit,in,False,2,kd_filter,65.639,8.585,20.066,,,
cifar10,dar_s,vit,vit,in,False,0,strip_kd,66.172,62.707,64.038,,,
cifar10,dar_s,vit,vit,in,False,1,strip_kd,65.221,65.917,68.077,,,
cifar10,dar_s,vit,vit,in,False,2,strip_kd,66.314,59.645,58.596,,,
cifar10,dar_s,vit,vit,in,False,0,ft,66.591,55.168,45.75,,,
cifar10,dar_s,vit,vit,in,False,1,ft,66.843,49.282,46.075,,,
cifar10,dar_s,vit,vit,in,False,2,ft,66.512,53.58,44.743,,,
cifar10,dar_s,vit,vit,in,False,0,nad,65.352,37.045,32.048,,,
cifar10,dar_s,vit,vit,in,False,1,nad,65.44,32.688,31.923,,,
cifar10,dar_s,vit,vit,in,False,2,nad,65.225,35.962,36.271,,,
cifar10,dar_s,vit,vit,in,False,0,tcd,66.77,6.818,7.951,,,
cifar10,dar_s,vit,vit,in,False,1,tcd,66.168,4.184,8.008,,,
cifar10,dar_s,vit,vit,in,False,2,tcd,65.95,5.059,9.159,,,
cifar10,dar_s,vit,vit,in,False,0,tcd_cal,67.428,4.983,9.555,,,
cifar10,dar_s,vit,vit,in,False,1,tcd_cal,68.202,5.923,9.115,,,
cifar10,dar_s,vit,vit,in,False,2,tcd_cal,66.718,5.8,8.489,,,
cifar10,dar_s,vit,vit,in,False,0,tcd_null,67.196,2.694,9.434,,,
cifar10,dar_s,vit,vit,in,False,1,tcd_null,66.423,4.416,9.371,,,
cifar10,dar_s,vit,vit,in,False,2,tcd_null,67.812,6.706,9.131,,,
cifar10,dar_s_off,vit,vit,in,False,0,teacher,70.55,51.914,79.296,,,
cifar10,dar_s_off,vit,vit,in,False,1,teacher,70.121,53.323,67.18,,,
cifar10,dar_s_off,vit,vit,in,False,2,teacher,70.305,59.223,70.55,,,
cifar10,dar_s_off,vit,vit,in,False,0,kd,66.161,33.889,62.085,,,
cifar10,dar_s_off,vit,vit,in,False,1,kd,66.16,35.949,63.378,,,
cifar10,dar_s_off,vit,vit,in,False,2,kd,65.975,29.941,69.218,,,
cifar10,dar_s_off,vit,vit,in,False,0,kd_filter,66.027,6.901,8.677,,,
cifar10,dar_s_off,vit,vit,in,False,1,kd_filter,66.731,7.884,7.907,,,
cifar10,dar_s_off,vit,vit,in,False,2,kd_filter,67.517,8.741,8.54,,,
cifar10,dar_s_off,vit,vit,in,False,0,strip_kd,66.162,29.697,50.308,,,
cifar10,dar_s_off,vit,vit,in,False,1,strip_kd,65.947,28.499,55.617,,,
cifar10,dar_s_off,vit,vit,in,False,2,strip_kd,66.454,32.268,57.421,,,
cifar10,dar_s_off,vit,vit,in,False,0,tcd,66.504,11.935,19.906,,,
cifar10,dar_s_off,vit,vit,in,False,1,tcd,66.668,12.999,20.057,,,
cifar10,dar_s_off,vit,vit,in,False,2,tcd,66.536,9.953,18.602,,,
cifar10,dar_s_off,vit,vit,in,False,0,tcd_cal,66.776,17.683,30.476,,,
cifar10,dar_s_off,vit,vit,in,False,1,tcd_cal,65.929,17.798,27.267,,,
cifar10,dar_s_off,vit,vit,in,False,2,tcd_cal,66.53,16.433,23.761,,,
cifar10,dar_s_off,vit,vit,in,False,0,tcd_null,67.156,12.834,22.195,,,
cifar10,dar_s_off,vit,vit,in,False,1,tcd_null,66.508,11.535,24.181,,,
cifar10,dar_s_off,vit,vit,in,False,2,tcd_null,66.233,11.816,21.4,,,
cifar10,clean,vit,vit,in,False,0,teacher,71.789,,,,,
cifar10,clean,vit,vit,in,False,1,teacher,72.525,,,,,
cifar10,clean,vit,vit,in,False,2,teacher,72.286,,,,,
cifar10,clean,vit,vit,in,False,0,kd,67.144,,,,,
cifar10,clean,vit,vit,in,False,1,kd,68.823,,,,,
cifar10,clean,vit,vit,in,False,2,kd,67.428,,,,,
cifar10,clean,vit,vit,in,False,0,kd_filter,68.56,,,,,
cifar10,clean,vit,vit,in,False,1,kd_filter,68.374,,,,,
cifar10,clean,vit,vit,in,False,2,kd_filter,67.513,,,,,
cifar10,clean,vit,vit,in,False,0,strip_kd,68.123,,,,,
cifar10,clean,vit,vit,in,False,1,strip_kd,67.781,,,,,
cifar10,clean,vit,vit,in,False,2,strip_kd,67.212,,,,,
cifar10,clean,vit,vit,in,False,0,tcd,66.461,,,,,
cifar10,clean,vit,vit,in,False,1,tcd,66.014,,,,,
cifar10,clean,vit,vit,in,False,2,tcd,66.751,,,,,
cifar10,clean,vit,vit,in,False,0,tcd_cal,66.943,,,,,
cifar10,clean,vit,vit,in,False,1,tcd_cal,68.372,,,,,
cifar10,clean,vit,vit,in,False,2,tcd_cal,68.815,,,,,
cifar10,clean,vit,vit,in,False,0,tcd_null,67.406,,,,,
cifar10,clean,vit,vit,in,False,1,tcd_null,67.202,,,,,
cifar10,clean,vit,vit,in,False,2,tcd_null,66.809,,,,,"""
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

def fig_adaptive_vit():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=0.22, width_ratios=[1.35, 1]))
    prov = False
    meth = ['teacher', 'kd', 'strip_kd', 'bcu', 'kd_filter', 'tcd', 'tcd_null', 'tcd_cal']
    ax = axs[0]
    for i, (atk, nm) in enumerate((('dar_s', 'DAR-S'), ('dar_s_ap', 'DAR-S-AP'), ('dar_s_ae', 'DAR-S-AE'))):
        for k, m in enumerate(meth):
            x = i * (len(meth) + 1.5) + k
            prov |= bar(ax, x, 'main', atk, m, w=0.8)
        ax.text(i * (len(meth) + 1.5) + (len(meth) - 1) / 2, 103, nm, ha='center', fontsize=7)
    ax.set_xticks([]); ax.set_ylim(0, 110); ax.set_ylabel('ASR (%) \u2193')
    ax.set_title('a  adaptive attackers (CIFAR-10, ResNet-18 \u2192 MobileNetV2)', pad=10)
    ax.legend(handles=[Patch(color=COL[m], label=NAME[m]) for m in meth], fontsize=5.8, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.02))
    ax = axs[1]; meth2 = ['kd', 'strip_kd', 'kd_filter', 'tcd', 'tcd_null', 'tcd_cal']
    for i, (atk, nm) in enumerate((('dar_s', 'aligned 4\u00d74\n(inside \u03a0)'), ('dar_s_off', 'off-grid 5\u00d75\n(outside \u03a0)'))):
        for k, m in enumerate(meth2):
            prov |= bar(ax, i * (len(meth2) + 1.5) + k, 'vit', atk, m, w=0.8)
        ax.text(i * (len(meth2) + 1.5) + (len(meth2) - 1) / 2, 92, nm, ha='center', fontsize=6.3)
    ax.set_xticks([]); ax.set_ylim(0, 105); ax.set_title('b  ViT teacher and student (patch 4)', pad=10)
    stamp(fig, prov)
    return fig


style()
fig = fig_adaptive_vit()
fig.savefig('fig6_adaptive_vit.png')
fig.savefig('fig6_adaptive_vit.pdf')
plt.show()
print('saved fig6_adaptive_vit.png and fig6_adaptive_vit.pdf')
