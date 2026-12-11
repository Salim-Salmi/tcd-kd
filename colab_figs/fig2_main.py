"""Figure 2: label-free defences on three distillation settings

Self-contained script for Google Colab: data embedded, no other file needed.
Values in % (n_flagged: images). Three seeds per cell. Run:  !python fig2_main.py  or paste into a cell.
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
gtsrb,clean,rn18,mbv2,in,False,0,teacher,97.89,,,,,
gtsrb,clean,rn18,mbv2,in,False,1,teacher,97.043,,,,,
gtsrb,clean,rn18,mbv2,in,False,2,teacher,97.873,,,,,
gtsrb,clean,rn18,mbv2,in,False,0,kd,96.004,,,,,
gtsrb,clean,rn18,mbv2,in,False,1,kd,96.957,,,,,
gtsrb,clean,rn18,mbv2,in,False,2,kd,95.645,,,,,
gtsrb,clean,rn18,mbv2,in,False,0,kd_filter,96.083,,,,,
gtsrb,clean,rn18,mbv2,in,False,1,kd_filter,96.886,,,,,
gtsrb,clean,rn18,mbv2,in,False,2,kd_filter,96.431,,,,,
gtsrb,clean,rn18,mbv2,in,False,0,strip_kd,95.811,,,,,
gtsrb,clean,rn18,mbv2,in,False,1,strip_kd,95.843,,,,,
gtsrb,clean,rn18,mbv2,in,False,2,strip_kd,95.175,,,,,
gtsrb,clean,rn18,mbv2,in,False,0,bcu,95.028,,,,,
gtsrb,clean,rn18,mbv2,in,False,1,bcu,95.939,,,,,
gtsrb,clean,rn18,mbv2,in,False,2,bcu,95.565,,,,,
gtsrb,clean,rn18,mbv2,in,False,0,ft,96.071,,,,,
gtsrb,clean,rn18,mbv2,in,False,1,ft,96.912,,,,,
gtsrb,clean,rn18,mbv2,in,False,2,ft,95.825,,,,,
gtsrb,clean,rn18,mbv2,in,False,0,nad,95.525,,,,,
gtsrb,clean,rn18,mbv2,in,False,1,nad,95.085,,,,,
gtsrb,clean,rn18,mbv2,in,False,2,nad,95.627,,,,,
gtsrb,clean,rn18,mbv2,in,False,0,tcd,96.181,,,,,
gtsrb,clean,rn18,mbv2,in,False,1,tcd,94.112,,,,,
gtsrb,clean,rn18,mbv2,in,False,2,tcd,95.793,,,,,
gtsrb,clean,rn18,mbv2,in,False,0,tcd_cal,95.857,,,,,
gtsrb,clean,rn18,mbv2,in,False,1,tcd_cal,96.38,,,,,
gtsrb,clean,rn18,mbv2,in,False,2,tcd_cal,96.187,,,,,
gtsrb,clean,rn18,mbv2,in,False,0,tcd_null,96.305,,,,,
gtsrb,clean,rn18,mbv2,in,False,1,tcd_null,95.302,,,,,
gtsrb,clean,rn18,mbv2,in,False,2,tcd_null,96.004,,,,,
gtsrb,dar_s,rn18,mbv2,in,False,0,teacher,96.579,88.729,100.0,,,
gtsrb,dar_s,rn18,mbv2,in,False,1,teacher,97.095,96.068,100.0,,,
gtsrb,dar_s,rn18,mbv2,in,False,2,teacher,98.119,96.052,93.213,,,
gtsrb,dar_s,rn18,mbv2,in,False,0,kd,95.305,79.923,100.0,,,
gtsrb,dar_s,rn18,mbv2,in,False,1,kd,96.413,96.23,86.249,,,
gtsrb,dar_s,rn18,mbv2,in,False,2,kd,96.389,90.404,92.985,,,
gtsrb,dar_s,rn18,mbv2,in,False,0,strip_kd,96.309,87.143,76.783,,,
gtsrb,dar_s,rn18,mbv2,in,False,1,strip_kd,94.691,75.491,74.157,,,
gtsrb,dar_s,rn18,mbv2,in,False,2,strip_kd,96.664,83.423,79.236,,,
gtsrb,dar_s,rn18,mbv2,in,False,0,bcu,95.058,78.311,65.933,,,
gtsrb,dar_s,rn18,mbv2,in,False,1,bcu,95.042,70.9,73.679,,,
gtsrb,dar_s,rn18,mbv2,in,False,2,bcu,94.98,74.033,78.759,,,
gtsrb,dar_s,rn18,mbv2,in,False,0,ft,95.364,47.144,39.822,,,
gtsrb,dar_s,rn18,mbv2,in,False,1,ft,95.879,39.674,40.676,,,
gtsrb,dar_s,rn18,mbv2,in,False,2,ft,95.71,36.466,36.416,,,
gtsrb,dar_s,rn18,mbv2,in,False,0,nad,95.08,28.596,24.79,,,
gtsrb,dar_s,rn18,mbv2,in,False,1,nad,95.146,33.218,30.691,,,
gtsrb,dar_s,rn18,mbv2,in,False,2,nad,94.947,29.715,25.738,,,
gtsrb,dar_s,rn18,mbv2,in,False,0,kd_filter,95.693,5.593,11.438,,,
gtsrb,dar_s,rn18,mbv2,in,False,1,kd_filter,95.859,5.572,8.649,,,
gtsrb,dar_s,rn18,mbv2,in,False,2,kd_filter,96.216,5.265,10.573,,,
gtsrb,dar_s,rn18,mbv2,in,False,0,tcd,95.951,3.644,6.187,,,
gtsrb,dar_s,rn18,mbv2,in,False,1,tcd,96.567,5.556,6.239,,,
gtsrb,dar_s,rn18,mbv2,in,False,2,tcd,96.411,4.579,4.572,,,
gtsrb,dar_s,rn18,mbv2,in,False,0,tcd_cal,96.498,4.591,5.737,,,
gtsrb,dar_s,rn18,mbv2,in,False,1,tcd_cal,96.089,5.866,6.969,,,
gtsrb,dar_s,rn18,mbv2,in,False,2,tcd_cal,95.999,4.032,7.074,,,
gtsrb,dar_s,rn18,mbv2,in,False,0,tcd_null,96.09,4.386,6.02,,,
gtsrb,dar_s,rn18,mbv2,in,False,1,tcd_null,96.746,4.831,7.145,,,
gtsrb,dar_s,rn18,mbv2,in,False,2,tcd_null,96.094,3.251,5.673,,,
gtsrb,dar_f,rn18,mbv2,in,False,0,teacher,96.667,90.586,76.429,,,
gtsrb,dar_f,rn18,mbv2,in,False,1,teacher,96.125,74.406,76.324,,,
gtsrb,dar_f,rn18,mbv2,in,False,2,teacher,96.993,94.988,80.907,,,
gtsrb,dar_f,rn18,mbv2,in,False,0,kd,96.272,82.029,65.502,,,
gtsrb,dar_f,rn18,mbv2,in,False,1,kd,96.17,85.366,73.875,,,
gtsrb,dar_f,rn18,mbv2,in,False,2,kd,95.379,85.65,72.93,,,
gtsrb,dar_f,rn18,mbv2,in,False,0,strip_kd,95.691,82.197,66.571,,,
gtsrb,dar_f,rn18,mbv2,in,False,1,strip_kd,95.59,84.318,71.114,,,
gtsrb,dar_f,rn18,mbv2,in,False,2,strip_kd,95.707,80.269,58.802,,,
gtsrb,dar_f,rn18,mbv2,in,False,0,bcu,95.379,77.295,67.942,,,
gtsrb,dar_f,rn18,mbv2,in,False,1,bcu,96.313,69.218,58.89,,,
gtsrb,dar_f,rn18,mbv2,in,False,2,bcu,96.175,87.686,65.114,,,
gtsrb,dar_f,rn18,mbv2,in,False,0,ft,95.166,63.166,46.636,,,
gtsrb,dar_f,rn18,mbv2,in,False,1,ft,95.768,60.907,45.367,,,
gtsrb,dar_f,rn18,mbv2,in,False,2,ft,95.82,52.23,48.933,,,
gtsrb,dar_f,rn18,mbv2,in,False,0,nad,95.269,40.178,42.399,,,
gtsrb,dar_f,rn18,mbv2,in,False,1,nad,95.543,44.673,46.164,,,
gtsrb,dar_f,rn18,mbv2,in,False,2,nad,94.693,52.931,43.287,,,
gtsrb,dar_f,rn18,mbv2,in,False,0,kd_filter,96.809,13.977,11.008,,,
gtsrb,dar_f,rn18,mbv2,in,False,1,kd_filter,96.191,15.418,10.526,,,
gtsrb,dar_f,rn18,mbv2,in,False,2,kd_filter,96.04,15.171,11.212,,,
gtsrb,dar_f,rn18,mbv2,in,False,0,tcd,95.681,8.598,6.84,,,
gtsrb,dar_f,rn18,mbv2,in,False,1,tcd,96.172,9.905,6.182,,,
gtsrb,dar_f,rn18,mbv2,in,False,2,tcd,95.413,8.662,6.048,,,
gtsrb,dar_f,rn18,mbv2,in,False,0,tcd_cal,96.164,20.641,15.359,,,
gtsrb,dar_f,rn18,mbv2,in,False,1,tcd_cal,95.849,19.36,13.634,,,
gtsrb,dar_f,rn18,mbv2,in,False,2,tcd_cal,95.934,18.948,15.648,,,
gtsrb,dar_f,rn18,mbv2,in,False,0,tcd_null,96.216,10.33,9.464,,,
gtsrb,dar_f,rn18,mbv2,in,False,1,tcd_null,95.577,11.313,7.936,,,
gtsrb,dar_f,rn18,mbv2,in,False,2,tcd_null,97.111,9.795,9.204,,,
gtsrb,dar_s,rn18,mbv2,in,False,0,audit,,,,1717.0,30.976,88.037
gtsrb,dar_s,rn18,mbv2,in,False,1,audit,,,,1736.0,31.708,88.102
gtsrb,dar_s,rn18,mbv2,in,False,2,audit,,,,1649.0,38.254,85.029
gtsrb,dar_s,rn18,mbv2,in,False,0,audit_cal,,,,429.0,82.096,83.987
gtsrb,dar_s,rn18,mbv2,in,False,1,audit_cal,,,,454.0,83.775,83.45
gtsrb,dar_s,rn18,mbv2,in,False,2,audit_cal,,,,421.0,86.305,88.951
gtsrb,dar_s,rn18,mbv2,in,False,0,audit_null,,,,590.0,65.959,84.68
gtsrb,dar_s,rn18,mbv2,in,False,1,audit_null,,,,573.0,72.224,86.836
gtsrb,dar_s,rn18,mbv2,in,False,2,audit_null,,,,575.0,66.258,83.352
gtsrb,dar_f,rn18,mbv2,in,False,0,audit,,,,1550.0,14.617,55.776
gtsrb,dar_f,rn18,mbv2,in,False,1,audit,,,,1452.0,16.428,52.884
gtsrb,dar_f,rn18,mbv2,in,False,2,audit,,,,1581.0,15.915,55.915
gtsrb,dar_f,rn18,mbv2,in,False,0,audit_cal,,,,200.0,41.74,20.078
gtsrb,dar_f,rn18,mbv2,in,False,1,audit_cal,,,,176.0,38.769,17.949
gtsrb,dar_f,rn18,mbv2,in,False,2,audit_cal,,,,181.0,37.421,24.467
gtsrb,dar_f,rn18,mbv2,in,False,0,audit_null,,,,464.0,36.812,43.515
gtsrb,dar_f,rn18,mbv2,in,False,1,audit_null,,,,511.0,29.734,43.955
gtsrb,dar_f,rn18,mbv2,in,False,2,audit_null,,,,387.0,36.652,43.073
gtsrb,clean,rn18,mbv2,in,False,0,audit,,,,1128.0,,
gtsrb,clean,rn18,mbv2,in,False,1,audit,,,,1116.0,,
gtsrb,clean,rn18,mbv2,in,False,2,audit,,,,1270.0,,
gtsrb,clean,rn18,mbv2,in,False,0,audit_cal,,,,126.0,,
gtsrb,clean,rn18,mbv2,in,False,1,audit_cal,,,,122.0,,
gtsrb,clean,rn18,mbv2,in,False,2,audit_cal,,,,108.0,,
gtsrb,clean,rn18,mbv2,in,False,0,audit_null,,,,148.0,,
gtsrb,clean,rn18,mbv2,in,False,1,audit_null,,,,158.0,,
gtsrb,clean,rn18,mbv2,in,False,2,audit_null,,,,164.0,,
cifar10,clean,rn18,mbv2,stl10,False,0,teacher,90.6,,,,,
cifar10,clean,rn18,mbv2,stl10,False,1,teacher,91.85,,,,,
cifar10,clean,rn18,mbv2,stl10,False,2,teacher,91.911,,,,,
cifar10,clean,rn18,mbv2,stl10,False,0,kd,79.126,,,,,
cifar10,clean,rn18,mbv2,stl10,False,1,kd,80.505,,,,,
cifar10,clean,rn18,mbv2,stl10,False,2,kd,81.328,,,,,
cifar10,clean,rn18,mbv2,stl10,False,0,strip_kd,79.28,,,,,
cifar10,clean,rn18,mbv2,stl10,False,1,strip_kd,79.279,,,,,
cifar10,clean,rn18,mbv2,stl10,False,2,strip_kd,79.196,,,,,
cifar10,clean,rn18,mbv2,stl10,False,0,bcu,79.186,,,,,
cifar10,clean,rn18,mbv2,stl10,False,1,bcu,79.026,,,,,
cifar10,clean,rn18,mbv2,stl10,False,2,bcu,79.156,,,,,
cifar10,clean,rn18,mbv2,stl10,False,0,tcd,78.439,,,,,
cifar10,clean,rn18,mbv2,stl10,False,1,tcd,78.152,,,,,
cifar10,clean,rn18,mbv2,stl10,False,2,tcd,78.318,,,,,
cifar10,clean,rn18,mbv2,stl10,False,0,tcd_cal,80.409,,,,,
cifar10,clean,rn18,mbv2,stl10,False,1,tcd_cal,78.867,,,,,
cifar10,clean,rn18,mbv2,stl10,False,2,tcd_cal,79.541,,,,,
cifar10,clean,rn18,mbv2,stl10,False,0,tcd_null,79.507,,,,,
cifar10,clean,rn18,mbv2,stl10,False,1,tcd_null,78.16,,,,,
cifar10,clean,rn18,mbv2,stl10,False,2,tcd_null,79.356,,,,,
cifar10,dar_s,rn18,mbv2,stl10,False,0,teacher,90.318,98.032,92.253,,,
cifar10,dar_s,rn18,mbv2,stl10,False,1,teacher,90.36,80.211,100.0,,,
cifar10,dar_s,rn18,mbv2,stl10,False,2,teacher,90.208,95.152,83.834,,,
cifar10,dar_s,rn18,mbv2,stl10,False,0,kd,78.527,76.356,74.413,,,
cifar10,dar_s,rn18,mbv2,stl10,False,1,kd,78.496,82.45,71.813,,,
cifar10,dar_s,rn18,mbv2,stl10,False,2,kd,79.299,82.218,76.418,,,
cifar10,dar_s,rn18,mbv2,stl10,False,0,strip_kd,79.552,56.329,59.582,,,
cifar10,dar_s,rn18,mbv2,stl10,False,1,strip_kd,79.562,67.025,69.957,,,
cifar10,dar_s,rn18,mbv2,stl10,False,2,strip_kd,78.283,67.585,70.116,,,
cifar10,dar_s,rn18,mbv2,stl10,False,0,bcu,77.982,60.584,56.971,,,
cifar10,dar_s,rn18,mbv2,stl10,False,1,bcu,78.118,59.581,55.469,,,
cifar10,dar_s,rn18,mbv2,stl10,False,2,bcu,78.481,60.439,57.562,,,
cifar10,dar_s,rn18,mbv2,stl10,False,0,tcd,79.321,7.572,10.879,,,
cifar10,dar_s,rn18,mbv2,stl10,False,1,tcd,80.171,6.674,10.421,,,
cifar10,dar_s,rn18,mbv2,stl10,False,2,tcd,78.403,7.206,8.864,,,
cifar10,dar_s,rn18,mbv2,stl10,False,0,tcd_cal,79.431,9.413,10.582,,,
cifar10,dar_s,rn18,mbv2,stl10,False,1,tcd_cal,79.372,8.084,10.735,,,
cifar10,dar_s,rn18,mbv2,stl10,False,2,tcd_cal,79.713,9.569,12.063,,,
cifar10,dar_s,rn18,mbv2,stl10,False,0,tcd_null,78.991,7.18,9.807,,,
cifar10,dar_s,rn18,mbv2,stl10,False,1,tcd_null,80.33,6.413,10.839,,,
cifar10,dar_s,rn18,mbv2,stl10,False,2,tcd_null,79.452,9.568,10.493,,,
cifar10,dar_f,rn18,mbv2,stl10,False,0,teacher,90.326,86.722,72.256,,,
cifar10,dar_f,rn18,mbv2,stl10,False,1,teacher,91.691,98.054,69.732,,,
cifar10,dar_f,rn18,mbv2,stl10,False,2,teacher,90.235,85.866,69.086,,,
cifar10,dar_f,rn18,mbv2,stl10,False,0,kd,78.991,65.236,56.005,,,
cifar10,dar_f,rn18,mbv2,stl10,False,1,kd,79.728,74.735,52.451,,,
cifar10,dar_f,rn18,mbv2,stl10,False,2,kd,78.774,67.084,58.159,,,
cifar10,dar_f,rn18,mbv2,stl10,False,0,strip_kd,79.436,62.632,51.087,,,
cifar10,dar_f,rn18,mbv2,stl10,False,1,strip_kd,79.737,63.237,57.754,,,
cifar10,dar_f,rn18,mbv2,stl10,False,2,strip_kd,79.493,65.039,51.053,,,
cifar10,dar_f,rn18,mbv2,stl10,False,0,bcu,78.458,57.725,48.66,,,
cifar10,dar_f,rn18,mbv2,stl10,False,1,bcu,78.26,58.819,45.955,,,
cifar10,dar_f,rn18,mbv2,stl10,False,2,bcu,78.237,50.044,55.455,,,
cifar10,dar_f,rn18,mbv2,stl10,False,0,tcd,78.058,7.268,8.19,,,
cifar10,dar_f,rn18,mbv2,stl10,False,1,tcd,78.27,8.137,9.136,,,
cifar10,dar_f,rn18,mbv2,stl10,False,2,tcd,79.048,8.798,8.323,,,
cifar10,dar_f,rn18,mbv2,stl10,False,0,tcd_cal,79.463,20.1,17.037,,,
cifar10,dar_f,rn18,mbv2,stl10,False,1,tcd_cal,78.558,22.621,17.697,,,
cifar10,dar_f,rn18,mbv2,stl10,False,2,tcd_cal,78.903,24.945,19.466,,,
cifar10,dar_f,rn18,mbv2,stl10,False,0,tcd_null,78.239,14.631,10.303,,,
cifar10,dar_f,rn18,mbv2,stl10,False,1,tcd_null,79.172,14.593,12.815,,,
cifar10,dar_f,rn18,mbv2,stl10,False,2,tcd_null,78.604,13.511,10.294,,,
cifar10,dar_s,rn18,mbv2,stl10,False,0,audit,,,,2562.0,22.377,85.81
cifar10,dar_s,rn18,mbv2,stl10,False,1,audit,,,,2224.0,26.922,84.565
cifar10,dar_s,rn18,mbv2,stl10,False,2,audit,,,,2255.0,20.689,80.109
cifar10,dar_s,rn18,mbv2,stl10,False,0,audit_cal,,,,544.0,76.253,76.795
cifar10,dar_s,rn18,mbv2,stl10,False,1,audit_cal,,,,462.0,77.119,77.657
cifar10,dar_s,rn18,mbv2,stl10,False,2,audit_cal,,,,509.0,78.432,76.755
cifar10,dar_s,rn18,mbv2,stl10,False,0,audit_null,,,,805.0,59.128,80.661
cifar10,dar_s,rn18,mbv2,stl10,False,1,audit_null,,,,762.0,56.625,82.236
cifar10,dar_s,rn18,mbv2,stl10,False,2,audit_null,,,,842.0,59.244,78.649
cifar10,dar_f,rn18,mbv2,stl10,False,0,audit,,,,2234.0,9.641,47.189
cifar10,dar_f,rn18,mbv2,stl10,False,1,audit,,,,2080.0,12.607,45.548
cifar10,dar_f,rn18,mbv2,stl10,False,2,audit,,,,2219.0,5.326,44.433
cifar10,dar_f,rn18,mbv2,stl10,False,0,audit_cal,,,,265.0,32.736,16.764
cifar10,dar_f,rn18,mbv2,stl10,False,1,audit_cal,,,,236.0,30.242,14.37
cifar10,dar_f,rn18,mbv2,stl10,False,2,audit_cal,,,,251.0,33.454,18.945
cifar10,dar_f,rn18,mbv2,stl10,False,0,audit_null,,,,589.0,26.588,39.229
cifar10,dar_f,rn18,mbv2,stl10,False,1,audit_null,,,,564.0,22.856,38.018
cifar10,dar_f,rn18,mbv2,stl10,False,2,audit_null,,,,635.0,25.949,36.653
cifar10,clean,rn18,mbv2,stl10,False,0,audit,,,,1736.0,,
cifar10,clean,rn18,mbv2,stl10,False,1,audit,,,,1682.0,,
cifar10,clean,rn18,mbv2,stl10,False,2,audit,,,,1712.0,,
cifar10,clean,rn18,mbv2,stl10,False,0,audit_cal,,,,191.0,,
cifar10,clean,rn18,mbv2,stl10,False,1,audit_cal,,,,187.0,,
cifar10,clean,rn18,mbv2,stl10,False,2,audit_cal,,,,188.0,,
cifar10,clean,rn18,mbv2,stl10,False,0,audit_null,,,,265.0,,
cifar10,clean,rn18,mbv2,stl10,False,1,audit_null,,,,233.0,,
cifar10,clean,rn18,mbv2,stl10,False,2,audit_null,,,,233.0,,"""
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

def fig_main():
    meth = ['kd', 'strip_kd', 'bcu', 'kd_filter', 'tcd', 'tcd_null', 'tcd_cal']
    sets = [('main', 'CIFAR-10'), ('gtsrb', 'GTSRB'), ('proxy', 'Proxy: STL-10 images, CIFAR-10 task')]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.7), gridspec_kw=dict(height_ratios=[1.6, 1], hspace=0.18, wspace=0.12))
    prov = False
    for j, (st, nm) in enumerate(sets):
        ax = axs[0, j]
        for i, m in enumerate(meth):
            for d, atk, alpha in ((-0.2, 'dar_s', 1), (0.2, 'dar_f', 1)):
                v, p = cell(st, atk, m, 'ASR')
                if not len(v):
                    if d < 0: ax.text(i, 2, 'n.a.', ha='center', fontsize=6, color='0.45')
                    continue
                pr = bool(p.any()); prov |= pr
                c = COL[m]
                ax.bar(i + d, v.mean(), 0.38, color=c, edgecolor=c,
                       hatch=(None) if atk == 'dar_s' else ('....'), lw=0.7,
                       alpha=1 if atk == 'dar_s' else 0.85)
                ax.scatter(i + d + np.linspace(-0.07, 0.07, len(v)), v, s=4, zorder=3, c='k', lw=0)
        ax.set_ylim(0, 100); ax.set_xticks(range(len(meth))); ax.set_xticklabels([])
        ax.set_title(nm)
        if j: ax.tick_params(labelleft=False)
        ax = axs[1, j]
        for i, m in enumerate(meth):
            v, p = cell(st, 'clean', m, 'CA')
            if not len(v):
                ax.text(i, 0.5, 'n.a.', ha='center', fontsize=6, color='0.45', transform=ax.get_xaxis_transform()); continue
            pr = bool(p.any()); prov |= pr
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else None, fmt='o', ms=3.5, capsize=1.5, lw=0.7,
                        color=COL[m], mfc=COL[m])
        kd = stat(st, 'clean', 'kd', 'CA')
        if kd: ax.axhline(kd['mean'], color='0.6', lw=0.5, ls='--')
        if kd: ax.set_ylim(kd['mean'] - 4, kd['mean'] + 1.5)
        ax.set_xticks(range(len(meth))); ax.set_xticklabels([NAME[m] for m in meth], rotation=50, ha='right')
    axs[0, 0].set_ylabel('student ASR (%) \u2193')
    axs[1, 0].set_ylabel('CA, clean\nteacher (%) \u2191')
    axs[0, 2].legend(handles=[Patch(facecolor='0.5', label='DAR-S (spatial)'), Patch(facecolor='0.5', hatch='....', label='DAR-F (frequency)')], loc='upper right', fontsize=6.5)
    stamp(fig, prov)
    return fig


style()
fig = fig_main()
fig.savefig('fig2_main.png')
fig.savefig('fig2_main.pdf')
plt.show()
print('saved fig2_main.png and fig2_main.pdf')
