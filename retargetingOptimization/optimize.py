import numpy as np
from scipy.optimize import least_squares, minimize, LinearConstraint, Bounds
from icubKinematics import RightArmKin, LeftArmKin, HeadKinematics, Rx, RightLegKin, LeftLegKin, Rz, Ry
import pandas as pd
import matplotlib.pyplot as plt

## DEFINE JOINT LIMITS FOR iCub
CLIPS = {'Torso pitch': (-48.5, 48.5), 'Torso roll': (-26.5, 26.5), 'Torso yaw': (-16.5, 67),
         'Shoulder pitch': (-94, 5.0), 'Shoulder roll': (16, 159.5), 'Shoulder yaw': (-30, 79), 'Elbow angle': (15, 105),
         'Neck pitch': (-28.5, 20), 'Neck roll': (-18.5, 18.5), 'Neck yaw': (-43.5, 43.5),
         'Hip pitch': (-29, 84), 'Hip roll': (1, 84), 'Hip yaw': (-69, 69), 'Knee angle': (-99, 0)}

CLIPS = {key: (np.deg2rad(val[0]), np.deg2rad(val[1])) for key, val in CLIPS.items()}

## SMOOTHING CONSTANT (the higher, the smoother the trajectory)
SMOOTHING_CONST = 0.1

# def pack_angles(wtheta, htheta, rtheta, ltheta):
def pack_angles(rtheta, ltheta):
    # Combine waist, head, right arm, and left arm angles into a single array
    # return np.hstack((wtheta, htheta, rtheta, ltheta))
    return np.hstack((rtheta, ltheta))

def unpack_angles(angles):
    r = angles[0:4]
    l = angles[4:8]
    return r, l

def residuals(x, reference, weights=[1,1,1,1,1,1,1,1,1], wtheta=[0,0,0], htheta=[0,0,0]):
    # unpack the angles
    r, l = unpack_angles(x)
    w = wtheta
    h = htheta

    # calculate the positions
    shoulderR, elbowR, handR = RightArmKin(w, r)
    shoulderL, elbowL, handL = LeftArmKin(w, l)
    eyeL, eyeR = HeadKinematics(w, h)
    hipL, _, _ = LeftLegKin([0,0,0,0])
    hipR, _, _ = RightLegKin([0,0,0,0])

    # shoulder vec
    shoulder_vec = (shoulderL - shoulderR) / np.linalg.norm(shoulderL - shoulderR)
    ref_shoulder_vec = (reference['shoulderL'] - reference['shoulderR']) / np.linalg.norm(reference['shoulderL'] - reference['shoulderR'])
    # upper arm
    upper_armL_vec = (elbowL - shoulderL) / np.linalg.norm(elbowL - shoulderL)
    ref_upper_armL_vec = (reference['elbowL'] - reference['shoulderL']) / np.linalg.norm(reference['elbowL'] - reference['shoulderL'])
    upper_armR_vec = (elbowR - shoulderR) / np.linalg.norm(elbowR - shoulderR)
    ref_upper_armR_vec = (reference['elbowR'] - reference['shoulderR']) / np.linalg.norm(reference['elbowR'] - reference['shoulderR'])

    # lower arm
    lower_armL_vec = (handL - elbowL) / np.linalg.norm(handL - elbowL)
    ref_lower_armL_vec = (reference['handL'] - reference['elbowL']) / np.linalg.norm(reference['handL'] - reference['elbowL'])
    lower_armR_vec = (handR - elbowR) / np.linalg.norm(handR - elbowR)
    ref_lower_armR_vec = (reference['handR'] - reference['elbowR']) / np.linalg.norm(reference['handR'] - reference['elbowR'])

    # torso vec
    torso_vec = (hipR + hipL)/2 - (shoulderR + shoulderL)/2
    torso_vec = torso_vec / np.linalg.norm(torso_vec)
    ref_torso_vec = (reference['hipR'] + reference['hipL'])/2 - (reference['shoulderR'] + reference['shoulderL'])/2
    ref_torso_vec = ref_torso_vec / np.linalg.norm(ref_torso_vec)

    # eye vecs
    eye_vec = (eyeR - eyeL) / np.linalg.norm(eyeR - eyeL)
    ref_eye_vec = (reference['eyeR'] - reference['eyeL']) / np.linalg.norm(reference['eyeR'] - reference['eyeL'])

    neck_to_eyeL_vec = (eyeL - (shoulderL + shoulderR)/2) / np.linalg.norm(eyeL - (shoulderL + shoulderR)/2)
    ref_neck_to_eyeL_vec = (reference['eyeL'] - (reference['shoulderL'] + reference['shoulderR'])/2) / np.linalg.norm(reference['eyeL'] - (reference['shoulderL'] + reference['shoulderR'])/2)
    neck_to_eyeR_vec = (eyeR - (shoulderL + shoulderR)/2) / np.linalg.norm(eyeR - (shoulderL + shoulderR)/2)
    ref_neck_to_eyeR_vec = (reference['eyeR'] - (reference['shoulderL'] + reference['shoulderR'])/2) / np.linalg.norm(reference['eyeR'] - (reference['shoulderL'] + reference['shoulderR'])/2)

    # get the residuals as a weighted sum of differences of vectors
    rs = np.concatenate([
        weights[0]*(shoulder_vec - ref_shoulder_vec),
        weights[1]*(upper_armL_vec - ref_upper_armL_vec),
        weights[2]*(lower_armL_vec - ref_lower_armL_vec),
        weights[3]*(upper_armR_vec - ref_upper_armR_vec),
        weights[4]*(lower_armR_vec - ref_lower_armR_vec),
        # weights[5]*(torso_vec - ref_torso_vec),
        # weights[6]*(eye_vec - ref_eye_vec),
        # weights[7]*(neck_to_eyeL_vec - ref_neck_to_eyeL_vec),
        # weights[8]*(neck_to_eyeR_vec - ref_neck_to_eyeR_vec)

    ])

    return rs

def optimize_pose(initw, initr, initl, inith, reference_positions, bounds, weights = [1, 1, 1, 1, 1, 1, 1, 1, 1], verbose=0, q_prev=None, lam=0.1):
    # define bounds and initial guess
    x0 = pack_angles(initr, initl)
    lb = np.array(bounds)[:, 0]
    ub = np.array(bounds)[:, 1]
    bnds = Bounds(lb, ub)

    # add smoothing term to the residuals
    def objective(x):
        r = residuals(x, reference_positions, weights, initw, inith)
        if q_prev is None:
            return np.sum(r**2)
        smooth = np.sqrt(lam) * (x - q_prev)
        return np.sum(r**2) + np.sum(smooth**2)

    # add linear constraints for iCub shoulders
    c=1.71
    A = np.array([[c, -c, 0, 0, 0, 0, 0, 0],
                  [c, -c, -c, 0, 0, 0, 0, 0],
                   [0, 1, 1, 0, 0, 0, 0, 0],
                   [-c, c, c, 0, 0, 0, 0, 0],
                    [0, -1, -1, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, c, -c, 0, 0],
                    [0, 0, 0, 0, c, -c, -c, 0],
                    [0, 0, 0, 0, 0, 1, 1, 0],
                    [0, 0, 0, 0, -c, c, c, 0],
                    [0, 0, 0, 0, 0, -1, -1, 0] ])
    b = np.array([[347], [366.57], [66.6], [112.42], [213.3]])
    b = b*np.pi/180
    b = np.vstack([b, b])
    b = b.ravel()
    constraints = []
    lin_con = LinearConstraint(A, -b+1e-4, np.inf)
    constraints.append(lin_con)

    # call the optimizer
    res = minimize(
        objective,
        x0,
        method='trust-constr',
        bounds=bnds,
        constraints=[],
        options={'verbose': 0}
    )

    # define the results
    opt_r,  opt_l = unpack_angles(res.x)
    opt_w = initw
    opt_h = inith
    shoulderR, elbowR, handR = RightArmKin(opt_w, opt_r)
    shoulderL, elbowL, handL = LeftArmKin(opt_w, opt_l)
    eyeL, eyeR = HeadKinematics(opt_w, opt_h)

    return {
        'result': res,
        'opt_w': opt_w,
        'opt_h': opt_h,
        'opt_r': opt_r,
        'opt_l': opt_l,
        'final_pos': {
            'shoulderL': shoulderL,
            'elbowL': elbowL,
            'handL': handL,
            'shoulderR': shoulderR,
            'elbowR': elbowR,
            'handR': handR,
            'eyeL': eyeL,
            'eyeR': eyeR
        }
    }

def optimize_legs(initll, initrl, reference_positions, bounds, weights = [1,1,1,1,1,1], verbose=2, q_prev=None, lam=0.1):
    # different function for legs only
    # define bounds and initial guess
    x0 = np.hstack((initll, initrl))
    lb = np.array(bounds)[:, 0]
    ub = np.array(bounds)[:, 1]

    # calculate residuals
    def leg_residuals(x, reference, weights=[1,1,1,1,1,1]):
        ll = x[0:4]
        rl = x[4:8]
        hipL, kneeL, ankleL = LeftLegKin(ll)
        hipR, kneeR, ankleR = RightLegKin(rl)

        thigh_vecL = kneeL - hipL
        thigh_vecL = thigh_vecL / np.linalg.norm(thigh_vecL)
        ref_thigh_vecL = reference['kneeL'] - reference['hipL']
        ref_thigh_vecL = ref_thigh_vecL / np.linalg.norm(ref_thigh_vecL)

        thigh_vecR = kneeR - hipR
        thigh_vecR = thigh_vecR / np.linalg.norm(thigh_vecR)
        ref_thigh_vecR = reference['kneeR'] - reference['hipR']
        ref_thigh_vecR = ref_thigh_vecR / np.linalg.norm(ref_thigh_vecR)

        calf_vecL = ankleL - kneeL
        calf_vecL = calf_vecL / np.linalg.norm(calf_vecL)
        ref_calf_vecL = reference['ankleL'] - reference['kneeL']
        ref_calf_vecL = ref_calf_vecL / np.linalg.norm(ref_calf_vecL)

        calf_vecR = ankleR - kneeR
        calf_vecR = calf_vecR / np.linalg.norm(calf_vecR)
        ref_calf_vecR = reference['ankleR'] - reference['kneeR']
        ref_calf_vecR = ref_calf_vecR / np.linalg.norm(ref_calf_vecR)

        rs = np.concatenate([
            weights[0]*(thigh_vecL - ref_thigh_vecL),
            weights[1]*(calf_vecL - ref_calf_vecL),
            weights[3]*(thigh_vecR - ref_thigh_vecR),
            weights[4]*(calf_vecR - ref_calf_vecR)
        ])

        # add smoothing term
        if q_prev is not None:
            smooth = np.sqrt(lam) * (x - q_prev)
            rs = np.concatenate([rs, smooth])

        return rs

    # use least squares to optimize (we do not need additional constraints here)
    res = least_squares(
            leg_residuals,
            x0,
            args=(reference_positions, weights),
            bounds=(lb, ub),
            method = 'trf',
            jac='2-point',
            verbose=verbose,
            xtol=1e-9,
            ftol=1e-9,
            gtol=1e-9,
            max_nfev=1000
    )

    # extract the results
    opt_ll = res.x[0:4]
    opt_rl = res.x[4:8]
    hipL, kneeL, ankleL = LeftLegKin(opt_ll)
    hipR, kneeR, ankleR = RightLegKin(opt_rl)
    return {
        'result': res,
        'opt_ll': opt_ll,
        'opt_rl': opt_rl,
        'final_pos': {
            'hipL': hipL,
            'kneeL': kneeL,
            'ankleL': ankleL,
            'hipR': hipR,
            'kneeR': kneeR,
            'ankleR': ankleR
        }
    }

def process_reference_line(rarm, larm, body, lleg, rleg, ref_line, transformationMatrix=np.eye(4)):
    '''
    We extract icub points and reference positions - there is some transformation to be done here (rotations and shifting)
    '''
    # calculate where to shift center of mass
    rShoulder, rElbow, rHand = RightArmKin([body['Torso pitch'], body['Torso roll'], body['Torso yaw']], 
                                  [rarm['Shoulder pitch'], rarm['Shoulder roll'], rarm['Shoulder yaw'], rarm['Elbow angle']])
    lShoulder, lElbow, lHand = LeftArmKin([body['Torso pitch'], body['Torso roll'], body['Torso yaw']],
                                    [larm['Shoulder pitch'], larm['Shoulder roll'], larm['Shoulder yaw'], larm['Elbow angle']])
    lHip, lKnee, LAnkle = LeftLegKin([lleg['Hip pitch'], lleg['Hip roll'], lleg['Hip yaw'], lleg['Knee angle']])  
    rHip, RKnee, Rankle = RightLegKin([rleg['Hip pitch'], rleg['Hip roll'], rleg['Hip yaw'], rleg['Knee angle']])
    
    icubpoints = {
        'shoulderL': lShoulder,
        'shoulderR': rShoulder,
        'elbowL': lElbow,
        'elbowR': rElbow,
        'handL': lHand,
        'handR': rHand,
        'hipL': lHip,
        'hipR': rHip,
        'kneeL': lKnee,
        'kneeR': RKnee,
        'ankleL': LAnkle,
        'ankleR': Rankle
    }
    
    center = (rHip + lHip) / 4 + (rShoulder + lShoulder) / 4

    # reference_positions = {
    #     'shoulderL': [ref_line['LeftShoulder_canonical_1'], ref_line['LeftShoulder_canonical_2'], ref_line['LeftShoulder_canonical_3']],
    #     'elbowL': [ref_line['LeftElbow_canonical_1'], ref_line['LeftElbow_canonical_2'], ref_line['LeftElbow_canonical_3']],
    #     'handL': [ref_line['LeftWrist_canonical_1'], ref_line['LeftWrist_canonical_2'], ref_line['LeftWrist_canonical_3']],
    #     'shoulderR': [ref_line['RightShoulder_canonical_1'], ref_line['RightShoulder_canonical_2'], ref_line['RightShoulder_canonical_3']],
    #     'elbowR': [ref_line['RightElbow_canonical_1'], ref_line['RightElbow_canonical_2'], ref_line['RightElbow_canonical_3']],
    #     'handR': [ref_line['RightWrist_canonical_1'], ref_line['RightWrist_canonical_2'], ref_line['RightWrist_canonical_3']],
    #     'eyeL': [ref_line['LeftEye_canonical_1'], ref_line['LeftEye_canonical_2'], ref_line['LeftEye_canonical_3']],
    #     'eyeR': [ref_line['RightEye_canonical_1'], ref_line['RightEye_canonical_2'], ref_line['RightEye_canonical_3']],
    #     'hipR': [ref_line['RightHip_canonical_1'], ref_line['RightHip_canonical_2'], ref_line['RightHip_canonical_3']],
    #     'hipL': [ref_line['LeftHip_canonical_1'], ref_line['LeftHip_canonical_2'], ref_line['LeftHip_canonical_3']],
    #     'kneeR': [ref_line['RightKnee_canonical_1'], ref_line['RightKnee_canonical_2'], ref_line['RightKnee_canonical_3']],
    #     'kneeL': [ref_line['LeftKnee_canonical_1'], ref_line['LeftKnee_canonical_2'], ref_line['LeftKnee_canonical_3']],
    #     'ankleR': [ref_line['RightAnkle_canonical_1'], ref_line['RightAnkle_canonical_2'], ref_line['RightAnkle_canonical_3']],
    #     'ankleL': [ref_line['LeftAnkle_canonical_1'], ref_line['LeftAnkle_canonical_2'], ref_line['LeftAnkle_canonical_3']]
    # }
    reference_positions = {}

    reference_positions = {
        'shoulderL': [ref_line['LShoulder_canonical_1'], ref_line['LShoulder_canonical_2'], ref_line['LShoulder_canonical_3']],
        'elbowL': [ref_line['LElbow_canonical_1'], ref_line['LElbow_canonical_2'], ref_line['LElbow_canonical_3']],
        'handL': [ref_line['LWrist_canonical_1'], ref_line['LWrist_canonical_2'], ref_line['LWrist_canonical_3']],
        'shoulderR': [ref_line['RShoulder_canonical_1'], ref_line['RShoulder_canonical_2'], ref_line['RShoulder_canonical_3']],
        'elbowR': [ref_line['RElbow_canonical_1'], ref_line['RElbow_canonical_2'], ref_line['RElbow_canonical_3']],
        'handR': [ref_line['RWrist_canonical_1'], ref_line['RWrist_canonical_2'], ref_line['RWrist_canonical_3']],
        'eyeL': [ref_line['LEye_canonical_1'], ref_line['LEye_canonical_2'], ref_line['LEye_canonical_3']],
        'eyeR': [ref_line['REye_canonical_1'], ref_line['REye_canonical_2'], ref_line['REye_canonical_3']],
        'hipR': [ref_line['RHip_canonical_1'], ref_line['RHip_canonical_2'], ref_line['RHip_canonical_3']],
        'hipL': [ref_line['LHip_canonical_1'], ref_line['LHip_canonical_2'], ref_line['LHip_canonical_3']],
        'kneeR': [ref_line['RKnee_canonical_1'], ref_line['RKnee_canonical_2'], ref_line['RKnee_canonical_3']],
        'kneeL': [ref_line['LKnee_canonical_1'], ref_line['LKnee_canonical_2'], ref_line['LKnee_canonical_3']],
        'ankleR': [ref_line['RAnkle_canonical_1'], ref_line['RAnkle_canonical_2'], ref_line['RAnkle_canonical_3']],
        'ankleL': [ref_line['LAnkle_canonical_1'], ref_line['LAnkle_canonical_2'], ref_line['LAnkle_canonical_3']]
    }

    old_ref = reference_positions.copy()
    

    for key in reference_positions.keys():
        reference_positions[key] = np.array(reference_positions[key])
    # now we have to rotate all reference positions around x, by 90 degrees 
    # alpha = np.pi / 2
    # R = Rx(alpha)
    # R2 = Rz(-np.pi/2)

    # R = Rz(np.pi)
    # R2 = Ry(-alpha)
    # transformationMatrix = R2 @ R

    for key in reference_positions.keys():
        reference_positions[key] = transformationMatrix @ (reference_positions[key])
    ref_center = (reference_positions['hipR'] + reference_positions['hipL']) / 4 + (reference_positions['shoulderR'] + reference_positions['shoulderL']) / 4
    for key in reference_positions.keys():
        reference_positions[key] = reference_positions[key] - ref_center + center

    return reference_positions, icubpoints

def clip_angles(data):
    clipped_data = data.copy()
    for key in CLIPS.keys():
        if key in data.keys():
            clipped_data[key] = np.clip(data[key], CLIPS[key][0], CLIPS[key][1])
    return clipped_data

def process_clipped(data):
    processed_data = data.copy()
    for key in CLIPS.keys():
        low_bound = CLIPS[key][0]
        high_bound = CLIPS[key][1]
        if key in data.keys():
            last_clipped_value = None
            for i in range(len(data)):
                angle = data[key].iloc[i]
                if abs(angle - low_bound) < 1e-5 or abs(angle - high_bound) < 1e-5:
                    if last_clipped_value is None:
                        last_clipped_value = angle
                    else:
                        if abs(last_clipped_value - angle) > 1e-5:
                            processed_data[key].iloc[i] = last_clipped_value
                    last_clipped_value = processed_data[key].iloc[i]
    return processed_data

if __name__ == "__main__":
    folder = "/media/ondra/T7/pers/project_iCub/motion-retargeting/joint_angle_calculation/data"
    rarm = pd.read_csv(f'{folder}/right_arm_angles_processed.csv')
    body = pd.read_csv(f'{folder}/body_joint_angles_processed.csv')
    larm = pd.read_csv(f'{folder}/left_arm_angles_processed.csv')
    lleg = pd.read_csv(f'{folder}/left_leg_angles_processed.csv')
    rleg = pd.read_csv(f'{folder}/right_leg_angles_processed.csv')

    rarm = np.deg2rad(rarm)
    larm = np.deg2rad(larm)
    body = np.deg2rad(body)
    lleg = np.deg2rad(lleg)
    rleg = np.deg2rad(rleg)

    # fig = plt.figure()
    # ax = fig.add_subplot(111)
    # ax.plot(np.rad2deg(rarm['Shoulder pitch']), label='Shoulder pitch R')
    larm = clip_angles(larm)
    rarm = clip_angles(rarm)
    # ax.plot(np.rad2deg(rarm['Shoulder pitch']), label='Clipped Shoulder pitch R')
    lleg = clip_angles(lleg)
    rleg = clip_angles(rleg)
    body = clip_angles(body)

    references = pd.read_csv("/media/ondra/T7/pers/project_iCub/rijen2025/OriginalData/KW_all_data_rescaled_to_iCub.csv")
    optimized_joint_angles = pd.DataFrame()
    q_prev = None
    leg_q_prev = None


    # start the optimization frame by frame
    for frame in range(len(body)):
        print(f"Optimizing frame {frame+1}/{len(body)}")
        idx = frame
        ref_line = references.iloc[idx]
        reference_positions, icubpoints = process_reference_line(rarm.iloc[idx], larm.iloc[idx], body.iloc[idx], lleg.iloc[idx], rleg.iloc[idx], ref_line)

        ref_wtheta = [body.iloc[idx]['Torso pitch'], body.iloc[idx]['Torso roll'], body.iloc[idx]['Torso yaw']]
        ref_rtheta = [rarm.iloc[idx]['Shoulder pitch'], rarm.iloc[idx]['Shoulder roll'], rarm.iloc[idx]['Shoulder yaw'], rarm.iloc[idx]['Elbow angle']]
        ref_ltheta = [larm.iloc[idx]['Shoulder pitch'], larm.iloc[idx]['Shoulder roll'], larm.iloc[idx]['Shoulder yaw'], larm.iloc[idx]['Elbow angle']]
        ref_htheta = [body.iloc[idx]['Neck pitch'], body.iloc[idx]['Neck roll'], body.iloc[idx]['Neck yaw']]
        
        bounds = [CLIPS['Shoulder pitch'], CLIPS['Shoulder roll'], CLIPS['Shoulder yaw'], CLIPS['Elbow angle'],
                CLIPS['Shoulder pitch'], CLIPS['Shoulder roll'], CLIPS['Shoulder yaw'], CLIPS['Elbow angle']]

        result = optimize_pose(ref_wtheta, ref_rtheta, ref_ltheta, ref_htheta, reference_positions, bounds, q_prev=q_prev, lam=SMOOTHING_CONST)
        q_prev = result['result'].x # for smoothing

        ref_lleg = [lleg.iloc[idx]['Hip pitch'], lleg.iloc[idx]['Hip roll'], lleg.iloc[idx]['Hip yaw'], lleg.iloc[idx]['Knee angle']]
        ref_rleg = [rleg.iloc[idx]['Hip pitch'], rleg.iloc[idx]['Hip roll'], rleg.iloc[idx]['Hip yaw'], rleg.iloc[idx]['Knee angle']]

        bounds = [CLIPS['Hip pitch'], CLIPS['Hip roll'], CLIPS['Hip yaw'], CLIPS['Knee angle'],
                CLIPS['Hip pitch'], CLIPS['Hip roll'], CLIPS['Hip yaw'], CLIPS['Knee angle']]
        leg_result = optimize_legs(ref_lleg, ref_rleg, reference_positions, bounds, verbose=0, q_prev=leg_q_prev, lam=SMOOTHING_CONST)
        leg_q_prev = leg_result['result'].x

        res_angles = {'Torso pitch': result['opt_w'][0], 'Torso roll': result['opt_w'][1], 'Torso yaw': result['opt_w'][2],
                    'Neck pitch': result['opt_h'][0], 'Neck roll': result['opt_h'][1], 'Neck yaw': result['opt_h'][2],
                    'Shoulder pitch R': result['opt_r'][0], 'Shoulder roll R': result['opt_r'][1], 'Shoulder yaw R': result['opt_r'][2], 'Elbow angle R': result['opt_r'][3],
                    'Shoulder pitch L': result['opt_l'][0], 'Shoulder roll L': result['opt_l'][1], 'Shoulder yaw L': result['opt_l'][2], 'Elbow angle L': result['opt_l'][3],
                     'Hip pitch L': leg_result['opt_ll'][0], 'Hip roll L': leg_result['opt_ll'][1], 'Hip yaw L': leg_result['opt_ll'][2], 'Knee angle L': leg_result['opt_ll'][3],
                     'Hip pitch R': leg_result['opt_rl'][0], 'Hip roll R': leg_result['opt_rl'][1], 'Hip yaw R': leg_result['opt_rl'][2], 'Knee angle R': leg_result['opt_rl'][3]}
        for key in res_angles.keys():
            res_angles[key] = np.rad2deg(res_angles[key])
        if len(optimized_joint_angles) == 0:
            optimized_joint_angles = pd.DataFrame([res_angles])
        else:
            optimized_joint_angles = pd.concat([optimized_joint_angles, pd.DataFrame([res_angles])], ignore_index=True)
    optimized_joint_angles.to_csv('/media/ondra/T7/pers/project_iCub/motion-retargeting/kw_optimized_nolimits.csv', index=False)
    