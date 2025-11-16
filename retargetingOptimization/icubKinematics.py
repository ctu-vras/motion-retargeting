import numpy as np
from numpy import sin, cos, pi

def Rx(alpha):
    '''
    returns the rotation matrix for a rotation of alpha around x axis
    alpha: angle in radians
    '''
    return np.array([[1, 0, 0],
                        [0, np.cos(alpha), -np.sin(alpha)],
                        [0, np.sin(alpha), np.cos(alpha)]])

def Ry(alpha):
    '''
    returns the rotation matrix for a rotation of alpha around y axis
    alpha: angle in radians
    '''
    return np.array([[np.cos(alpha), 0, np.sin(alpha)],
                     [0, 1, 0],
                     [-np.sin(alpha), 0, np.cos(alpha)]])

def Rz(alpha):
    '''
    returns the rotation matrix for a rotation of alpha around z axis
    alpha: angle in radians
    '''
    return np.array([[np.cos(alpha), -np.sin(alpha), 0],
                     [np.sin(alpha), np.cos(alpha), 0],
                     [0, 0, 1]])

def evalDHMatrix(a, d, alph, thet):
    '''
    Evaluate the Denavit-Hartenberg transformation matrix
    a: link length
    d: link offset
    alph: link twist
    thet: joint angle
    '''
    G = np.array([
        [np.cos(thet), -np.sin(thet)*np.cos(alph), np.sin(thet)*np.sin(alph), np.cos(thet)*a],
        [np.sin(thet), np.cos(thet)*np.cos(alph), -np.cos(thet)*np.sin(alph), np.sin(thet)*a],
        [0, np.sin(alph), np.cos(alph), d],
        [0, 0, 0, 1]
    ])
    return G

def RightArmKin(wtheta, rtheta):
    '''
    wtheta: list of 3 joint angles [wtheta2, wtheta1, wtheta0] (from base to shoulder)
    rtheta: list of 4 joint angles [rtheta0, rtheta1, rtheta2, rtheta3] (from shoulder to hand)
    '''
    ## waist
    G_01 = evalDHMatrix(32, 0, pi/2, wtheta[2])
    G_12 = evalDHMatrix(0, -5.5, pi/2, wtheta[1]-pi/2)
    G_23 = evalDHMatrix(-23.3647, -143.3, pi/2, wtheta[0] - 15*pi/180 - pi/2)

    Rz = np.array([[np.cos(-np.pi/2), -np.sin(-np.pi/2), 0, 0],
                   [np.sin(-np.pi/2),  np.cos(-np.pi/2), 0, 0],
                   [0,                 0,                 1, 0],
                   [0,                 0,                 0, 1]])

    M = np.array([[0, 0, 1, 0],
                [0, -1, 0, 0],
                [1, 0, 0, 0],
                [0, 0, 0, 1]])

    G_sL0 = Rz @ M
    G_sL1 = G_sL0@G_01
    G_sL2 = G_sL1@G_12
    G_sL3 = G_sL2@G_23

    theta0 = rtheta[0]
    theta1 = rtheta[1]
    theta2 = rtheta[2]
    theta3 = rtheta[3]
    theta4 = 0

    G_34 = evalDHMatrix(0, -107.74, pi/2, theta0-pi/2)
    G_45 = evalDHMatrix(0, 0, -pi/2, theta1-pi/2)
    G_56 = evalDHMatrix(  -15, -152.28,    -pi/2,    theta2-pi/2-15*pi/180); 
    G_67=evalDHMatrix(   15,       0,     pi/2,    theta3);
    G_78=evalDHMatrix(    0,  -141.3,     pi/2,    theta4-pi/2);
    G_sL4   = G_sL3  @ G_34
    G_sL5   = G_sL4  @ G_45
    G_sL6   = G_sL5  @ G_56
    G_sL7   = G_sL6  @ G_67
    G_sL8   = G_sL7  @ G_78

    shoulderPos = G_sL4[0:3, 3]
    elbowPos = G_sL7[0:3, 3]  
    handPos = G_sL8[0:3, 3]
    return shoulderPos, elbowPos, handPos


def LeftArmKin(wtheta, ltheta):
    '''
    wtheta: list of 3 joint angles [wtheta2, wtheta1, wtheta0] (from base to shoulder)
    ltheta: list of 4 joint angles [ltheta0, ltheta1, ltheta2, ltheta3] (from shoulder to hand)
    '''
    wtheta0 = wtheta[2]
    wtheta1 = wtheta[1]
    wtheta2 = wtheta[0]
    G_01 = evalDHMatrix(32, 0, pi/2, wtheta0)
    G_12 = evalDHMatrix(0, -5.5, pi/2, wtheta1 - pi/2)
    G_23 = evalDHMatrix(23.3647, -143.3, -pi/2, wtheta2 + 15*pi/180 + pi/2)
    alpha = -pi/2
    G_sL0 = np.array([[np.cos(alpha), -np.sin(alpha), 0, 0],
                      [np.sin(alpha),  np.cos(alpha), 0, 0],
                      [0,                 0,                 1, 0],
                      [0,                 0,                 0, 1]]) @ np.array([[0, 0, 1, 0], 
                                                                                 [0, -1, 0, 0],
                                                                                 [1, 0, 0, 0],
                                                                                 [0, 0, 0, 1]])
    G_sL1 = G_sL0 @ G_01
    G_sL2 = G_sL1 @ G_12
    G_sL3 = G_sL2 @ G_23

    theta0 = ltheta[0]
    theta1 = ltheta[1]
    theta2 = ltheta[2]
    theta3 = ltheta[3]
    theta4 = 0

    G_34=evalDHMatrix(   0,  107.74,    -pi/2, theta0+pi/2);
    G_45=evalDHMatrix(   0,       0,     pi/2, theta1-pi/2);
    G_56=evalDHMatrix(  15,  152.28,    -pi/2, theta2+pi/2-15*pi/180); 
    G_67=evalDHMatrix( -15,      0,     pi/2,  theta3); 
    G_78=evalDHMatrix(   0,   141.3,     pi/2, theta4-pi/2); 

    G_sL4   = G_sL3  @ G_34
    G_sL5   = G_sL4  @ G_45
    G_sL6   = G_sL5  @ G_56
    G_sL7   = G_sL6  @ G_67
    G_sL8   = G_sL7  @ G_78

    shoulderPos = G_sL4[0:3, 3]
    elbowPos = G_sL7[0:3, 3]  
    handPos = G_sL8[0:3, 3]
    return shoulderPos, elbowPos, handPos


def RightLegKin(rtheta):
    '''
    rtheta: list of 4 joint angles [rtheta0, rtheta1, rtheta2, rtheta3] (from hip to foot)
    '''
    rtheta0 = rtheta[0]
    rtheta1 = rtheta[1]
    rtheta2 = rtheta[2]
    rtheta3 = rtheta[3]
    rtheta4 = 0
    rtheta5 = 0

    RG_01 = evalDHMatrix(     0,        0,     pi/2,      rtheta0 + pi/2)
    RG_12 = evalDHMatrix(     0,        0,     pi/2,      rtheta1 + pi/2)
    RG_23 = evalDHMatrix(     -0.9175,   234.545,    -pi/2,      rtheta2 - pi/2)
    RG_34 = evalDHMatrix(-200.5,        0,     pi  ,      rtheta3+pi/2)
    RG_45 = evalDHMatrix(     0,        0,     pi/2,      rtheta4)
    RG_56 = evalDHMatrix( -68.05,        -3.5,     pi  ,       rtheta5)

    alpha = -pi/2
    RG_sL0 = np.array([[1, 0, 0, 0],
                   [0, np.cos(alpha), -np.sin(alpha), 0],
                   [0, np.sin(alpha),  np.cos(alpha), 0],
                   [0, 0, 0, 1]]) @ np.eye(4)
    RG_sL0[0:3,3]=np.array([[0, 68.1, -119.9]])
    RG_sL1 = RG_sL0@RG_01;
    RG_sL2 = RG_sL1@RG_12;
    RG_sL3 = RG_sL2@RG_23;
    RG_sL4 = RG_sL3@RG_34;
    RG_sL5 = RG_sL4@RG_45;
    RG_sL6 = RG_sL5@RG_56;

    hipPos = RG_sL1[0:3, 3]
    kneePos = RG_sL4[0:3, 3]
    footPos = RG_sL6[0:3, 3] 
    return hipPos, kneePos, footPos


def LeftLegKin(ltheta):
    '''
    ltheta: list of 4 joint angles [ltheta0, ltheta1, ltheta2, ltheta3] (from hip to foot)
    '''
    ltheta0 = ltheta[0]
    ltheta1 = ltheta[1]
    ltheta2 = ltheta[2]
    ltheta3 = ltheta[3]
    ltheta4 = 0
    ltheta5 = 0

    LG_01 = evalDHMatrix(     0,        0,     -pi/2,      ltheta0 + pi/2)
    LG_12 = evalDHMatrix(     0,        0,     -pi/2,      ltheta1 + pi/2)
    LG_23 = evalDHMatrix(     -0.9175,   -234.545,    pi/2,      ltheta2 - pi/2)
    LG_34 = evalDHMatrix(-200.5,        0,     pi  ,      ltheta3+pi/2)
    LG_45 = evalDHMatrix(     0,        0,     -pi/2,      ltheta4)
    LG_56 = evalDHMatrix( -68.05,        -3.5,     0  ,       ltheta5)

    alpha = -pi/2
    LG_sL0 = np.array([[1, 0, 0, 0],
                   [0, np.cos(alpha), -np.sin(alpha), 0],
                   [0, np.sin(alpha),  np.cos(alpha), 0],
                   [0, 0, 0, 1]]) @ np.eye(4)
    LG_sL0[0:3,3]=np.array([[0, -68.1, -119.9]])
    LG_sL1 = LG_sL0@LG_01
    LG_sL2 = LG_sL1@LG_12
    LG_sL3 = LG_sL2@LG_23
    LG_sL4 = LG_sL3@LG_34
    LG_sL5 = LG_sL4@LG_45
    LG_sL6 = LG_sL5@LG_56

    hipPos = LG_sL1[0:3, 3]
    kneePos = LG_sL4[0:3, 3]
    footPos = LG_sL6[0:3, 3]
    return hipPos, kneePos, footPos

def HeadKinematics(wtheta, htheta):
    '''
    wtheta: list of 3 joint angles [wtheta2, wtheta1, wtheta0] (from base to neck)
    htheta: list of 4 joint angles [htheta0, htheta1, htheta2, htheta3] (from neck to head)
    '''
    wtheta0 = wtheta[2]
    wtheta1 = wtheta[1]
    wtheta2 = wtheta[0]
    G_01 = evalDHMatrix(32, 0, pi/2, wtheta0)
    G_12 = evalDHMatrix(0, -5.5, pi/2, wtheta1 - pi/2)
    G_23 = evalDHMatrix(0.0, -223.3, -pi/2, wtheta2 - pi/2)
    alpha = -pi/2
    G_sL0 = np.array([[np.cos(alpha), -np.sin(alpha), 0, 0],
                    [np.sin(alpha),  np.cos(alpha), 0, 0],
                    [0,                 0,                 1, 0],
                    [0,                 0,                 0, 1]]) @ np.array([[0, 0, 1, 0], 
                                                                                [0, -1, 0, 0],
                                                                                [1, 0, 0, 0],
                                                                                [0, 0, 0, 1]])
    G_sL1 = G_sL0 @ G_01
    G_sL2 = G_sL1 @ G_12
    G_sL3 = G_sL2 @ G_23

    ##HEAD
    theta0 = htheta[0]
    theta1 = htheta[1]
    theta2 = htheta[2]
    theta3 = 0

    G_34=evalDHMatrix(    9.5,      0,     pi/2,      theta0 + pi/2);
    G_45=evalDHMatrix(     0,      0,    -pi/2,      theta1 - pi/2 ); 
    G_56=evalDHMatrix(   -50.9,   82.05,    -pi/2,      theta2 + pi/2) ; 
    G_67=evalDHMatrix(     0,     34,    -pi/2,      theta3); 
    Gp_67=evalDHMatrix(    0,    -34,    -pi/2,      theta3); 

    G_sL4   = G_sL3  @ G_34
    G_sL5   = G_sL4  @ G_45
    G_sL6   = G_sL5  @ G_56
    G_sL7   = G_sL6  @ G_67
    Gp_sL7  = G_sL6  @ Gp_67

    leftEyePos = G_sL7[0:3, 3]
    rightEyePos = Gp_sL7[0:3, 3]

    return leftEyePos, rightEyePos