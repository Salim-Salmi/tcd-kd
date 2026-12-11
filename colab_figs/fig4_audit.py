"""Figure 4: audit quality and calibration

Self-contained script for Google Colab: data embedded, no other file needed.
Values in % (n_flagged: images). Three seeds per cell. Run:  !python fig4_audit.py  or paste into a cell.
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

def fig_audit():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw=dict(wspace=0.42, width_ratios=[1.2, 1, 1]))
    prov = False
    var = [('audit', 'TCD (count)', '#1b7f3b'), ('audit_null', 'TCD-null', '#5aae61'), ('audit_cal', 'TCD-cal', '#0b4f2a'),
           ('audit_strip', 'STRIP (10%)', '#8c6bb1')]
    ax = axs[0]
    for i, atk in enumerate(['clean', 'dar_s', 'dar_f']):
        for k, (m, nm, c) in enumerate(var):
            v, p = cell('main', atk, m, 'n_flagged')
            if not len(v): continue
            pr = bool(p.any()); prov |= pr
            x = i + (k - 1.5) * 0.2
            ax.bar(x, v.mean(), 0.19, color=c, edgecolor=c, hatch=None, lw=0.6)
    ax.set_yscale('log'); ax.set_ylim(50, 6000); ax.set_yticks([100, 300, 1000, 3000]); ax.set_yticklabels(['100', '300', '1k', '3k'])
    ax.set_xticks(range(3)); ax.set_xticklabels(['Clean', 'DAR-S', 'DAR-F']); ax.set_title('a  flagged images (of 15k)')
    ax.legend(handles=[Patch(color=c, label=nm) for _, nm, c in var], fontsize=6, loc='upper left', ncol=2, bbox_to_anchor=(0, 1.02))
    ax = axs[1]
    for m, nm, c in var:
        for atk, mk in (('dar_s', 'o'), ('dar_f', '^')):
            pp, rr = stat('main', atk, m, 'flag_precision'), stat('main', atk, m, 'flag_recall_natural')
            if pp is None: continue
            pr = pp['prov']; prov |= pr
            ax.plot(rr['mean'], pp['mean'], mk, ms=5, color=c, mec=c, mew=1.0)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_xlabel('recall (%)'); ax.set_ylabel('precision (%)')
    ax.set_title('b  precision vs. recall')
    ax = axs[2]
    for m, nm, c in [('tcd', 'TCD', '#1b7f3b'), ('tcd_null', 'TCD-null', '#5aae61'), ('tcd_cal', 'TCD-cal', '#0b4f2a')]:
        for st, mk in (('main', 'o'), ('gtsrb', 's'), ('small', 'D')):
            kd, cl, af = stat(st, 'clean', 'kd', 'CA'), stat(st, 'clean', m, 'CA'), stat(st, 'dar_f', m, 'ASR')
            if None in (kd, cl, af): continue
            pr = kd['prov'] or cl['prov'] or af['prov']; prov |= pr
            ax.plot(cl['mean'] - kd['mean'], af['mean'], mk, ms=5, color=c, mec=c, mew=1.0)
    ax.set_xlabel('CA change on clean teacher\nvs. standard KD (pts)'); ax.set_ylabel('DAR-F student ASR (%)')
    axs[1].legend(handles=[Line2D([], [], marker='o', ls='', color='0.5', label='DAR-S'), Line2D([], [], marker='^', ls='', color='0.5', label='DAR-F')]
                  + [Patch(color=c, label=nm) for m, nm, c in var], fontsize=6, loc='upper left', bbox_to_anchor=(0, 1.0))
    ax.set_title('c  false-flag cost vs. frequency ASR')
    ax.legend(handles=[Line2D([], [], marker=mk, ls='', color='0.5', label=l) for mk, l in (('o', 'CIFAR main'), ('s', 'GTSRB'), ('D', 'ResNet-S'))],
              fontsize=6, loc='upper left')
    stamp(fig, prov)
    return fig


style()
fig = fig_audit()
fig.savefig('fig4_audit.png')
fig.savefig('fig4_audit.pdf')
plt.show()
print('saved fig4_audit.png and fig4_audit.pdf')
