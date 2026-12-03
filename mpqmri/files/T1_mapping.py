# -*- coding: utf-8 -*-
"""
Created on Wed Jan 18 11:20:48 2023

Author:
    Dennis C. Thomas
    Institute of Neuroradiology University Hospital Frankfurt
    
Date of completion of version 1 of 'Frankfurt_qMRI' python package:
    05/06/2024
    
"""
from scipy import optimize as opt
import numpy as np
from datetime import datetime
from functions.Useful_functions import fsl_brain_masking
from functions.Useful_functions import fsl_flirt_registration
from functions.Useful_functions import fsl_flirt_applyxfm
from functions.Useful_functions import threshold_masking
from functions.Useful_functions import split_all_echoes
from functions.Useful_functions import combine_echoes
from functions.Useful_functions import save_to_nifti
from functions.Useful_functions import split_nifti_filepath
import os
import nibabel as nib
import logging

logger = logging.getLogger()

class T1_mapping():
    
    """
    
    This class creates an object which makes it convenient to carry out
    T1 mapping using VFA method mGRE as carried out in Schall et. al, 
    PLoS One, 2018
    
    Parameters
    ----------
    gre_list : TYPE, list
        DESCRIPTION. A list of the two mGRE files acquired
    b1plus : TYPE, list
        DESCRIPTION. B1+ map coregistered to mGRE space
    FA_list : TYPE, list
        DESCRIPTION. A list of the two flip angles used
    TR_list : TYPE, list
        DESCRIPTION. A list of the two TRs used for the two mGREs
    nTE : TYPE, optional
        DESCRIPTION. Number of echoes to be used for the fitting. 
        The default is 5.
    mask : TYPE, optional
        DESCRIPTION. The default is None.
    slices : TYPE, optional
        DESCRIPTION. The default is all.
    x0: TYPE, float
        DESCRIPTION: Initialisation of T1 value. The default is 1000
        
        
    Functions:
    ----------
    
    run(): Runs the T1 mapping

    """

    
    
    def __init__(self, arguments, B1map_coreg, B0map):
        
        """
        Initialise the class by providing a single "arguments" dict which 
        contains the following parameters:
        
        """
        
        self.arguments = arguments
        self.gre1, self.gre2 = arguments.gre_list

        # FA should be in rad at this point
        self.FA1_orig, self.FA2_orig = arguments.FA_list
        
        self.b1plus = B1map_coreg
        self.TR_list = arguments.TR_list
        
        self.nTE = arguments.nTE
        self.slices = arguments.slices 
        
        self.shape = np.shape(arguments.b1plus)
        self.index = np.ones(np.shape(arguments.b1plus))
        
        self.initial_t1 = arguments.x0
        
        self.signal1 = self.gre2[..., 0:self.nTE] * np.sin(self.b1plus*self.FA1_orig)[..., None]
        self.signal2 = self.gre1[..., 0:self.nTE] * np.sin(self.b1plus*self.FA2_orig)[..., None]
        
        self.B1_corr_cos1 = np.cos(self.b1plus*self.FA1_orig)
        self.B1_corr_cos2 = np.cos(self.b1plus*self.FA2_orig)
        
        self.TR1 = arguments.TR_list[0]
        self.TR2 = arguments.TR_list[1]

        self.B0map = B0map
        self.B1map = B1map_coreg

        if arguments.Vendor == "Philips":
            if arguments.water_excitation_type is not None:
                self.water_excitation_type = arguments.water_excitation_type
            else:
                self.water_excitation_type = None
        elif arguments.Vendor == "Siemens":
            if arguments.water_excitation_type is not None:
                self.water_excitation_type = arguments.water_excitation_type
            else:
                self.water_excitation_type = 2
        

    def run(self):
        # Correct for B1 and B0 inhomogeneities and imperfect RF spoiling
        self._preprocess_data()

        # run non-linear approach
        self.T1 = np.zeros(self.shape)

        if self.slices is None:
            self.slice_range = range(np.shape(self.gre1)[2])
        else:
            self.slice_range = range(self.slices[0], self.slices[1])

        logger.info(f"T1 mapping: Start Time = {datetime.now().strftime('%H:%M:%S')}")

        self.mask=None
        if self.arguments.masking:
            self.brain_masking()
        
        for slice_idx in self.slice_range:
            self._process_slice(slice_idx)
            
        self.T1[~np.isfinite(self.T1)] = 0
        self.T1 = self.T1.clip(0, 10000)

        logger.info(f"T1 mapping: Stop Time = {datetime.now().strftime('%H:%M:%S')}")

        dst = os.path.split(self.arguments.gre2_path)[0]
        t1_name = 'T1_map_B1corr_%s_Spoilcorr_%s_%iechoes.nii.gz' % (self.arguments.b1plus_mapping,
                                                                  self.arguments.corr_for_imperfect_spoiling,
                                                                  self.arguments.nTE)

        save_to_nifti(path=dst, name=t1_name, data=self.T1, affine=self.arguments.affine)
        return self.T1
    
    
    def cost_function(self, T1, TR1, TR2, B1_corr_cos1, B1_corr_cos2, signal1, signal2):

        term1 = signal1 * (1-np.exp(-TR1/T1)) / (1-(B1_corr_cos1*np.exp(-TR1/T1)))
        term2 = signal2 * (1-np.exp(-TR2/T1)) / (1-(B1_corr_cos2*np.exp(-TR2/T1)))

        return term1-term2

    def _preprocess_data(self):
        # STEP 1: Correction for B1 inhomogeneities
        self.FA1 = self.b1plus * self.FA1_orig
        self.FA2 = self.b1plus * self.FA2_orig

        # STEP 2: Correction for B0 inhomogeneities
        self.FA1, self.FA2 = self.water_selective_fa_map([self.FA1, self.FA2])
        self.signal1 = self.gre2[..., 0:self.nTE] * np.sin(self.FA1)[..., None]
        self.signal2 = self.gre1[..., 0:self.nTE] * np.sin(self.FA2)[..., None]

        FA1_temp = np.rad2deg(self.FA1)
        FA2_temp = np.rad2deg(self.FA2)
        # save results to file
        dst = os.path.split(self.arguments.gre2_path)[0]
        save_to_nifti(path=dst, name="FA1_map_B1_B0_corr.nii.gz", data=FA1_temp, affine=self.arguments.affine)
        save_to_nifti(path=dst, name="FA2_map_B1_B0_corr.nii.gz", data=FA2_temp, affine=self.arguments.affine)

        # STEP 3: Correction for imperfect RF spoiling
        if self.arguments.corr_for_imperfect_spoiling:
            self.FA1, self.FA2 = self.corr_for_imperf_spoiling()

            self.signal1 = self.gre2[..., 0:self.nTE] * np.sin(self.FA1)[..., None]
            self.signal2 = self.gre1[..., 0:self.nTE] * np.sin(self.FA2)[..., None]

            self.B1_corr_cos1 = np.cos(self.FA1)
            self.B1_corr_cos2 = np.cos(self.FA2)

            FA1_temp = np.rad2deg(self.FA1)
            FA2_temp = np.rad2deg(self.FA2)
            # save results to file
            dst = os.path.split(self.arguments.gre2_path)[0]
            save_to_nifti(path=dst, name="FA1_map_B1_B0_Spoil_corr.nii.gz", data=FA1_temp, affine=self.arguments.affine)
            save_to_nifti(path=dst, name="FA2_map_B1_B0_Spoil_corr.nii.gz", data=FA2_temp, affine=self.arguments.affine)

        if self.arguments.coregister_mGREs:
            self.coregistration_mGREs()
    
    def _process_slice(self, slice_idx):
        
        index_slice = self.mask[..., slice_idx]
        cos1_slice = self.B1_corr_cos1[..., slice_idx]
        cos2_slice = self.B1_corr_cos2[..., slice_idx]
        signal1_slice = self.signal1[..., slice_idx, :]
        signal2_slice = self.signal2[..., slice_idx, :]

        mask_slice = np.ones(index_slice.shape) if self.mask is None else self.mask[..., slice_idx]
            
        logger.debug(f"Processing slice {slice_idx}/{len(self.slice_range)}")
        
        self.T1[..., slice_idx] = self._fit_t1_map(index_slice, cos1_slice, cos2_slice, signal1_slice, signal2_slice, mask_slice)
        

    def _fit_t1_map(self, index_slice, cos1_slice, cos2_slice, signal1_slice, signal2_slice, mask_slice):
        
        shape = np.shape(index_slice)
        flat_index = index_slice.ravel()
        flat_cos1 = cos1_slice.ravel()
        flat_cos2 = cos2_slice.ravel()
        flat_signal1 = signal1_slice.reshape(np.shape(flat_index) + (np.shape(signal1_slice)[-1],))
        flat_signal2 = signal2_slice.reshape(np.shape(flat_index) + (np.shape(signal2_slice)[-1],))
        flat_mask = mask_slice.ravel()
        
        t1_values = np.zeros(np.shape(flat_index))

        for INDEX in range(np.size(flat_index)):
            if flat_index[INDEX] and flat_mask[INDEX]:
                t1_values[INDEX] = opt.leastsq(self.cost_function, self.initial_t1,
                                               args=(self.TR1, self.TR2, flat_cos1[INDEX], flat_cos2[INDEX],
                                                     flat_signal1[INDEX, :], flat_signal2[INDEX, :]))[0][0]

        return t1_values.reshape(shape).clip(0, 10000)
    
    
    def brain_masking(self):
        
        if self.arguments.phantom is not True:
            
            fsl_brain_masking(self.arguments.gre2_path)

            dst, filename = split_nifti_filepath(self.arguments.gre2_path)

            mask_path = dst + '/' + filename + '_brain_mask.nii.gz'
            mask = nib.load(mask_path).get_fdata()

            self.mask = mask
            
        else:
            mask = threshold_masking(self.arguments.gre1_path, self.arguments.Phantom_mask_threshold_T1mapping)
            self.mask = mask

        return mask
        
    
    def corr_for_imperf_spoiling(self):
        
        spoilinc = self.arguments.spoil_increment
        FA1 = np.rad2deg(self.FA1)
        FA2 = np.rad2deg(self.FA2)

        if spoilinc==50:
             polyorder=5;
             P=np.zeros([polyorder+1,polyorder+1]);
             P[0,:]=[ 9.639e-1,  4.989e-3, -1.254e-4, -3.180e-6,  1.527e-7, -1.462e-9];
             P[1,:]=[ 5.880e-3, -1.056e-3,  4.801e-5, -8.549e-7,  5.382e-9,      0  ];
             P[2,:]=[ 4.143e-4, -4.920e-6, -1.560e-7,  2.282e-9,      0,         0  ];
             P[3,:]=[-1.059e-5,  2.334e-7, -1.189e-9,      0,         0,         0  ];
             P[4,:]=[ 9.449e-8, -1.025e-9,     0,          0,         0,         0  ];
             P[5,:]=[-4.255e-10,      0,        0,          0,         0,         0 ];

        elif spoilinc==117:
             polyorder=5;
             P=np.zeros([polyorder+1,polyorder+1]);
             P[0,:]=[ 9.381e-1,  4.266e-3,  2.535e-4, -2.289e-5,  5.402e-7, -4.146e-9 ];
             P[1,:]=[ 1.653e-2, -2.172e-3,  7.491e-5, -1.051e-6,  5.331e-9,      0  ];
             P[2,:]=[ 3.145e-4,  3.704e-5, -1.123e-6,  8.369e-9,      0,         0  ];
             P[3,:]=[-3.848e-5,  2.773e-7,  1.662e-9,      0,         0,         0  ];
             P[4,:]=[ 6.230e-7, -4.019e-9,     0,          0,         0,         0  ];
             P[5,:]=[-2.988e-9,      0,        0,          0,         0,         0  ];

        elif spoilinc==150:
             polyorder=5;
             P=np.zeros([polyorder+1,polyorder+1]);
             P[0,:]=[ 6.678e-1,  9.131e-2, -7.728e-3,  2.863e-4, -4.869e-6,  3.112e-8 ];
             P[1,:]=[-3.710e-2,  2.845e-3, -7.786e-5,  8.546e-7, -2.837e-9,      0  ];
             P[2,:]=[ 1.448e-3, -7.537e-5,  1.403e-6, -8.865e-9,      0,         0  ];
             P[3,:]=[-2.181e-5,  6.141e-7, -5.141e-9,      0,         0,         0  ];
             P[4,:]=[ 1.990e-7, -1.978e-9,     0,          0,         0,         0  ];
             P[5,:]=[-8.617e-10,     0,        0,          0,         0,         0  ];

        else:
          raise Exception('spoilinc must be 50 or 117 or 150')

        corr1 = np.zeros(FA1.shape)
        for k in range(polyorder+1):
            for l in range(polyorder+1):
                corr1 = corr1 + (P[k,l]*(FA1**(k))*(self.arguments.TR1**(l)))


        corr2 = np.zeros(FA2.shape)
        for k in range(polyorder+1):
            for l in range(polyorder+1):
                corr2 = corr2 + (P[k,l]*(FA2**(k))*(self.arguments.TR2**(l)))


        FA1 = np.deg2rad(FA1*corr1)
        FA2 = np.deg2rad(FA2*corr2)

        return FA1, FA2 #in radians

    def water_selective_fa_map(self, fa_list):
        """
        B0 correction for fat insensitive (water selective) excitation pulses
        b0map is the respective b0map in radians per sec
              b0map must have the same matrix size, FoV and resolution as vol1 and vol2!
              If no B0 correction is required: enter here a field of zeros, e.g. zeros(size(vol1))
        delta is the delay (in msec) between two subsequent RF pulses for fat insensitive excitation
              During delta, fat spins perform a half rotation relative to water spins
              At   3T: use delta=1.2 msec
              At 1.5T: use delta=2.4 msec
        excitation_type is the type of water excitation (fat insensitive excitation)
              excit_type=0  for non-selective excitation, i.e. single pulse with a nominal flip angle FA (returns FA as-is without any changes)
              excit_type=1  for fast water-selective excitation with a binomial 1-1 pulse, i.e time course FA/2 - delta - FA/2
              excit_type=2  for normal water-selective excitation with a binomial 1-2-1 pulse, i.e time course FA/4 - delta - FA/2- delta - FA/4

        author: Prof. Ralf Deichmann
        params:
            fa_list: List of flip angles (as integer) in radians
        return:
            flip angles list with flip angles corrected for the selected water_excitation_type
        """

        delta = 1.2
        phi_rad=self.B0map*delta*1e-3
        corrected_fa_list = []

        for fa in fa_list:

            if self.water_excitation_type == 1:
                mx = np.zeros_like(fa)
                my = np.zeros_like(fa)
                mz = np.ones_like(fa)

                # effect of first
                hx = mx * np.cos(fa / 2) + mz * np.sin(fa / 2)
                hz = mz * np.cos(fa / 2) - mx * np.sin(fa / 2)
                mx = hx
                mz = hz

                # Effect of dephasing
                hx = mx * np.cos(phi_rad) - my * np.sin(phi_rad)
                hy = my * np.cos(phi_rad) + mx * np.sin(phi_rad)
                mx = hx
                my = hy

                # Effect of 2nd pulse
                hx = mx * np.cos(fa / 2) + mz * np.sin(fa / 2)
                hz = mz * np.cos(fa / 2) - mx * np.sin(fa / 2)
                mx = hx
                mz = hz

                # Effective angle: tan(theta) = transverse / longitudinal magnetization
                fa_map_uncorr = np.rad2deg(np.arctan(np.sqrt(mx ** 2 + my ** 2) / mz))
                # Copy fa_map_uncorr into respective flip angle map, converted into radians
                corr_fa = np.deg2rad(fa_map_uncorr)
                corrected_fa_list.append(corr_fa)

            elif self.water_excitation_type == 2:
                # normal water-selective excitation with a binomial 1-2-1 pulse, i.e time course FA/4 - delta - FA/2- delta - FA/4
                # Start with purely longitudinal magnetization:
                mx = np.zeros_like(fa)
                my = np.zeros_like(fa)
                mz = np.ones_like(fa)

                # Effect of first RF pulse, i.e. rotation by fa/4 around y-axis:
                hx = mx * np.cos(fa/4) + mz * np.sin(fa/4)
                hz = mz * np.cos(fa/4) - mx * np.sin(fa/4)
                mx = hx
                mz = hz

                # Effect of dephasing, i.e. rotation by phi_rad around z-axis:
                hx = mx * np.cos(phi_rad) - my * np.sin(phi_rad)
                hy = my * np.cos(phi_rad) + mx * np.sin(phi_rad)
                mx = hx
                my = hy

                # Second RF pulse: rotation by fa/2 around y-axis
                hx = mx * np.cos(fa / 2) + mz * np.sin(fa / 2)
                hz = mz * np.cos(fa / 2) - mx * np.sin(fa / 2)
                mx = hx
                mz = hz

                # Dephasing: rotation by phi_rad around z-axis
                hx = mx * np.cos(phi_rad) - my * np.sin(phi_rad)
                hy = my * np.cos(phi_rad) + mx * np.sin(phi_rad)
                mx = hx
                my = hy

                # Third RF pulse: rotation by fa/4 around y-axis
                hx = mx * np.cos(fa / 4) + mz * np.sin(fa / 4)
                hz = mz * np.cos(fa / 4) - mx * np.sin(fa / 4)
                mx = hx
                mz = hz

                # Effective angle: tan(theta) = transverse / longitudinal magnetization
                fa_map_uncorr = np.rad2deg(np.arctan(np.sqrt(mx**2 + my**2) / mz))
                # Copy fa_map_uncorr into respective flip angle map, converted into radians
                corr_fa=np.deg2rad(fa_map_uncorr)
                corrected_fa_list.append(corr_fa)
            else:
                # assuming water_excitation_type = 0
                corrected_fa_list.append(fa)

        return corrected_fa_list

    def coregistration_mGREs(self):
        
        if self.arguments.coregister_mGREs:
            
            moving_nii = self.arguments.gre1_path
            fixed_nii = self.arguments.gre2_path
            matrix_file = fsl_flirt_registration(moving_nii, fixed_nii, dof=6)

            dst, filename1 = split_nifti_filepath(moving_nii)

            split_all_echoes(self.arguments.gre1_path)
            
            echoes_dict = dict()
            
            matrix_file = dst + '/' + matrix_file
            for i in range(np.shape(self.s1)[-1]):
                
                moving_nii = dst + '/' + filename1 + '_%i_echo'%(i+1) + '.nii.gz'
                fixed_nii = self.arguments.gre2_path
                out_path = fsl_flirt_applyxfm(moving_nii, fixed_nii, matrix_file)
                echoes_dict['se%i_path'%(i+1)] = dst + '/' + out_path + '.nii.gz'
            
            self.arguments.gre1_path = combine_echoes(arguments = echoes_dict, nechoes = np.shape(self.gre1)[-1])


    def run_linear_approach(self):
        # Correct for B1 and B0 inhomogeneities and imperfect RF spoiling
        self._preprocess_data()

        if self.arguments.masking:
            self.brain_masking()

        gre1 = self.gre1[:,:,:,0]
        gre2 = self.gre2[:,:,:,0]

        if self.mask is not None:
            mask = self.mask
        else:
            mask = np.ones(gre1.shape)

        x1 = gre1/np.tan(self.FA1)
        x2 = gre2/np.tan(self.FA2)
        y1 = gre1/np.sin(self.FA1)
        y2 = gre2/np.sin(self.FA2)

        slope = ((y2-y1)/(x2-x1))*mask

        slope[~np.isfinite(slope)] = 0

        slope[np.isnan(slope)] = 0

        t1map = (-1*self.TR1)*mask/np.log(slope)

        t1map[~np.isfinite(t1map)] = 0
        t1map = t1map.clip(0, 10000)

        dst = os.path.split(self.arguments.gre2_path)[0]
        save_to_nifti(path=dst, name="Slope.nii.gz", data=slope, affine=self.arguments.affine)
        save_to_nifti(path=dst, name="T1map_linear_approach.nii.gz", data=t1map, affine=self.arguments.affine)

        return t1map
        
            
            
            
            
            

            
            
            
    
        
