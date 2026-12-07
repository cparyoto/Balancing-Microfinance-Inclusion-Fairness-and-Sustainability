# general data processing libraries
import numpy as np
import math
from copy import deepcopy

# library for model
from sklearn.ensemble import AdaBoostRegressor as AdaBoost

# library to build GAIN model
from tensorflow import keras, cast, float32, GradientTape

# suppresing warning
import warnings
warnings.filterwarnings('ignore') # suppress overflow warnings



########## building GAIN models ##########

def build_model(n_features, hidden_layer_sizes):
    data_in = keras.layers.Input(shape=(n_features,))
    helper_in = keras.layers.Input(shape=(n_features,))
    model = keras.layers.Concatenate()([data_in, helper_in])
    for layer_size in hidden_layer_sizes:
        model = keras.layers.Dense(layer_size, activation='relu', \
                kernel_regularizer = keras.regularizers.l1_l2(\
                l1=1e-4, l2=1e-3))(model)
    model = keras.layers.Dense(n_features, activation='sigmoid')(model)
    return keras.models.Model(inputs=[data_in, helper_in], outputs=model)

def train_step(x_batch, m_batch, generator, discriminator, \
               bce, mse, g_opt, d_opt):
    
    HINT_RATE = 0.5 # probability of giving a "hint" to the Discriminator
    ALPHA = 100 # high alpha = more accuracy
    
    # create the hint matrix to reveal some of the mask to the discriminator
    h_mask = cast(np.random.binomial(1, HINT_RATE, size=m_batch.shape), \
                     float32)
    hint = m_batch * h_mask + 0.5 * (1 - h_mask)

    with GradientTape() as d_tape, GradientTape() as g_tape:
        
        g_sample = generator([x_batch, m_batch], training=True)
        x_hat = x_batch * m_batch + g_sample * (1 - m_batch)
        d_prob = discriminator([x_hat, hint], training=True)
        
        # loss alculations
        d_loss = bce(m_batch, d_prob) # discriminator loss
        g_loss_adv = bce(m_batch, d_prob) # generator loss
        g_loss_recon = mse(m_batch * x_batch, m_batch * g_sample)
        g_loss = g_loss_adv + ALPHA * g_loss_recon # total loss

    # update weights
    d_grad = d_tape.gradient(d_loss, discriminator.trainable_variables)
    d_opt.apply_gradients(zip(d_grad, discriminator.trainable_variables))
    
    g_grad = g_tape.gradient(g_loss, generator.trainable_variables)
    g_opt.apply_gradients(zip(g_grad, generator.trainable_variables))
    
    # print(g_loss)

def predict(X, M, generator):
    X = (M * X) + (1 - M) * generator([X, M]).numpy()
    return X



########## calculate rewards, acceptance, and default ##########

def R_A_def(N, A, status, amounts, rates, e, ngroup):
    
    # calculate rewards
    R = np.zeros([N,1])
    R[(A & status)] = amounts[A & status] * (rates[A & status] + e)
    R[A & ~status] = amounts[A & ~status] * (-1 + e)
    
    # calculate acceptance probability
    numA = sum(A) # number of acceptance

    # calculate default probability
    default_num = sum(A & ~status)

    # group reward
    R = R * ngroup
    
    return R, numA, default_num



########## running simulation ##########

def simulation(case_option, fairness, train_lim, \
               loan_data, israndom, isgroup, seed):
    
    
    if not israndom: # if want to set randomness seed for result reproduction
        np.random.seed(seed)
        
    
    ##### initialization #####
    
    Nt = np.zeros([case_option['t'],1]) # list to store applicants number

    # build gradient boost model
    loan_mdl_AdaBoost = AdaBoost(n_estimators=500, learning_rate=1, \
                                 loss='linear')
    
    # build GAIN models
    generator = build_model(case_option['ninfo'], \
                [100, 1000])
    discriminator = build_model(case_option['ninfo'], \
                [10])
    g_opt = keras.optimizers.Adam(0.001)
    d_opt = keras.optimizers.Adam(0.001)
    bce = keras.losses.BinaryCrossentropy()
    mse = keras.losses.MeanSquaredError()
    
    # picking data for initial training
    frac_p_train = 1
    while (frac_p_train >= 1) or (frac_p_train <= 0):
        s_id = np.random.randint(\
             low = 0, high = len(loan_data['status']), \
             size = [1,case_option['Nlim'][1]])
        features = deepcopy(loan_data['features'][s_id,:])[0,:,:]
        amounts = deepcopy(loan_data['amount'][s_id,:])[0,:,:]
        rates = deepcopy(loan_data['rate'][s_id,:])[0,:,:]
        status = deepcopy(loan_data['status'][s_id,:])[0,:,:]
        s_train = np.c_[amounts, rates, features] # combine information
        p_train_reg = np.zeros([case_option['Nlim'][1],1])
        p_train_reg[~(status)] = (-1 + case_option['e']) * amounts[~(status)]
        p_train_reg[status] = \
                        amounts[status] * (rates[status] + case_option['e'])
        p_train_bin = status[:,0].astype(int)
        frac_p_train = sum(p_train_bin)/len(p_train_bin)
        
        # perform GAIN initial training
        M_train = np.random.binomial(1, 0.5, size=s_train.shape)
        train_step(s_train.astype(np.float32), M_train.astype(np.float32), \
                   generator, discriminator, bce, mse, g_opt, d_opt)
            
    p_train = np.zeros([case_option['Nlim'][1],1])
    p_train[~(status)] = (-1 + case_option['e']) * amounts[~(status)]
    p_train[status] = amounts[status] * (rates[status] + case_option['e'])
    M_train = np.ones(s_train.shape)
    
    # initiate average cumulative rewards
    R_prfct_cum = np.zeros([case_option['t'],1])
    R_AdaBoost_cum = np.zeros([case_option['t'],1])
    
    # initiante acceptance ratio
    numA_prfct = np.zeros([case_option['t'],1])
    numA_AdaBoost = np.zeros([case_option['t'],1])
    ratioAs_prfct = np.zeros([case_option['t'],1])
    ratioAs_AdaBoost = np.zeros([case_option['t'],1])
    
    # initiate default probability
    default_prob_prfct = np.zeros([case_option['t'],1])
    default_num_AdaBoost = np.zeros([case_option['t'],1])
    default_prob_AdaBoost = np.zeros([case_option['t'],1])
    
    # initiate decision history
    A_hist_prfct = []
    A_hist_AdaBoost = []
    
    # Initialize the online CUSUM processor
    threshold = 0.5
    drift = 0.5
    n_min_check = 10
    mean_buffer = []
    
    # initiate biased acceptance ratios
    ratio2A_AdaBoost = np.zeros([case_option['t'],2])
    
    
    ##### simulation iterations #####
    
    for t_idx in range(case_option['t']):
        
        
        ### preprocess data ###
        
        # generate applicants number & info
        N = np.random.randint(\
            low = case_option['Nlim'][0], high = case_option['Nlim'][1]+1)
        Nt[t_idx] = deepcopy(N); sum_Nt = sum(Nt)
        nempty = math.ceil(case_option['r_empty']*N*(case_option['ninfo']-2))
    
        # picking data
        if t_idx < 200:
            s_id = np.random.randint(\
                 low = 0, \
                 high = int(len(loan_data['status'])/2), size = [1,N])
        else:
            s_id = np.random.randint(\
                 low = int(len(loan_data['status'])/2) + 1, \
                 high = len(loan_data['status']), size = [1,N])
        # s_id = np.random.randint(\
        #      low = 0, high = len(loan_data['status']), size = [1,N])
        features = deepcopy(loan_data['features'][s_id,:])[0,:,:]
        amounts = deepcopy(loan_data['amount'][s_id,:])[0,:,:]
        rates = deepcopy(loan_data['rate'][s_id,:])[0,:,:]
        status = deepcopy(loan_data['status'][s_id,:])[0,:,:]
        
        # assign group size
        if isgroup:
            ngroup = features[0,:,0]
            # s(:,1) = (4/max(s_data(:,1))).*ngroup
        else:
            ngroup = np.ones([len(s_id[0,:]),1])
        
        # assign empty
        empty_idx = np.random.randint(\
            low = 0, high = features.size, size = [1,int(nempty)])
        empty_idx_mask = np.zeros(features.size)
        empty_idx_mask[empty_idx] = 1
        empty_idx_mask = \
            np.reshape(empty_idx_mask.astype(bool), features.shape)
        features[empty_idx_mask] = np.nan
        M = np.ones(features.shape); M[empty_idx_mask] = 0
    
        # keep amount and rate information
        s = np.c_[amounts, rates, features]
        M = np.append(np.ones((N,2)), M, axis=1)
        
        # # dealing with empty information inderectly
        # for feature_idx in range(case_option['ninfo']):
        #     s_temp = deepcopy(s[:,feature_idx])
        #     s_temp[np.isnan(s_temp)] = np.nanmean(s_temp)
        #     s[:,feature_idx] = deepcopy(s_temp)
        # s[np.isnan(s)] = 0
        
        # get applications with biased attribute
        s01 = [s[:,fairness['feature_id']+2] == fairness['attributes'][0], \
               s[:,fairness['feature_id']+2] == fairness['attributes'][1]]
        
        
        ### perfect decision ###
    
        # calculate rewards
        R_prfct = np.zeros([N,1]);
        R_prfct[status] = amounts[status] * \
            (rates[status] + case_option['e'])
        
        # calculate acceptance probability
        numA_prfct[t_idx] = (R_prfct>0).sum() # number of acceptance
        ratioAs_prfct[t_idx] = sum(numA_prfct)/sum_Nt # acceptance ratio
        
        # default probability is always 0 for perfect scenario
        
        # group reward
        R_prfct = R_prfct * ngroup
        
        # store decision history
        A_hist_prfct = np.append(A_hist_prfct, status)
        
        
        ##### other approach #####
        
        # train GAIN
        s_train_ne = s_train.copy(); s_train_ne[~M_train.astype(bool)] = 0
        s_train_ne = predict(s_train_ne, M_train, generator)
        train_step(s_train_ne.astype(np.float32), M_train.astype(np.float32), \
                   generator, discriminator, bce, mse, g_opt, d_opt)
        
        # estimate empty data
        s_ne = s.copy(); s_ne[~M.astype(bool)] = 0
        s_ne = predict(s_ne, M, generator)
        
        # train model
        loan_mdl_AdaBoost.fit(s_train_ne, p_train[:,0])
        
        # making decision
        A_AdaBoost = (loan_mdl_AdaBoost.predict(s_ne)[:,None] > 0)
        
        # store decision history
        A_hist_AdaBoost = np.append(A_hist_AdaBoost, A_AdaBoost)
        
        # get reward, number of acceptance, and number of defaults
        R_AdaBoost, numA_AdaBoost[t_idx], default_num_AdaBoost[t_idx] = \
            R_A_def(N, A_AdaBoost, status, amounts, rates, \
            case_option['e'], ngroup)
        
        # calculate acceptance probability
        ratioAs_AdaBoost[t_idx] = sum(numA_AdaBoost)/sum_Nt # acceptance ratio
        
        # get biased acceptance ratios
        A01_AdaBoost = [A_AdaBoost & s01[0][:,None], \
                        A_AdaBoost & s01[1][:,None]]
        ratio2A_AdaBoost[t_idx,:] = (np.sum(A01_AdaBoost, axis=1) / \
                                     np.sum(s01, axis=1)[:,None]).reshape(1,2)

        # calculate default probability
        default_prob_AdaBoost[t_idx] = sum(default_num_AdaBoost) / \
            sum(numA_AdaBoost)
        
        # store data for next interpolation
        s_train = np.append(s_train, \
                                 s[A_AdaBoost[:,0]], axis=0)
        acptd_status = status[A_AdaBoost[:,0]] # status of accepted application
        acptd_amounts = amounts[A_AdaBoost[:,0]] # loan amount of the accepted
        acptd_rates = rates[A_AdaBoost[:,0]] # loan rates of the accepted
        p_to_add = np.zeros([len(acptd_status),1])
        p_to_add[~(acptd_status)] = (-1 + case_option['e']) * \
            acptd_amounts[~(acptd_status)]
        p_to_add[acptd_status] = acptd_amounts[acptd_status] * \
            (acptd_rates[acptd_status] + case_option['e'])
        # penalty for fairness
        match fairness['type']:
            case 2:
                if (ratio2A_AdaBoost[t_idx,0] < fairness['target_ratio']):
                    s010 = s01[0][A_AdaBoost[:,0]]
                    p_to_add[s010] = p_to_add[s010] + \
                        (fairness['factor'] * acptd_amounts[s010])
                if (ratio2A_AdaBoost[t_idx,1] < fairness['target_ratio']):
                    s011 = s01[1][A_AdaBoost[:,0]]
                    p_to_add[s011] = p_to_add[s011] + \
                        (fairness['factor'] * acptd_amounts[s011])
            case 3:
                s010 = s01[0][A_AdaBoost[:,0]]
                s011 = s01[1][A_AdaBoost[:,0]]
                if (ratio2A_AdaBoost[t_idx,0] > ratio2A_AdaBoost[t_idx,1]):
                    p_to_add[s010] = p_to_add[s010] - \
                        (fairness['factor'] * acptd_amounts[s010])
                    p_to_add[s011] = p_to_add[s011] + \
                        (fairness['factor'] * acptd_amounts[s011])
                elif (ratio2A_AdaBoost[t_idx,0] < ratio2A_AdaBoost[t_idx,1]):
                    p_to_add[s010] = p_to_add[s010] + \
                        (fairness['factor'] * acptd_amounts[s010])
                    p_to_add[s011] = p_to_add[s011] - \
                        (fairness['factor'] * acptd_amounts[s011])
        # store data with penalty
        p_train = np.append(p_train, \
                                 p_to_add, axis=0)
        M_train = np.append(M_train, M[A_AdaBoost[:,0]], axis=0)
        if (len(p_train) > train_lim):
            s_train = s_train[-train_lim:,:]
            p_train = p_train[-train_lim:]
            M_train = M_train[-train_lim:]
        
        # checking if there is changes
        mean_buffer.append(R_AdaBoost_cum[max(0,t_idx-2)]) # store data
        if len(mean_buffer) > n_min_check: # check when there is enough
            current_mean = np.mean(mean_buffer)
            s_neg = max(0, (current_mean - R_AdaBoost_cum[t_idx-1] - drift))
            if s_neg > threshold: # detect changes
                s_train = s_train[-10:,:]
                p_train = p_train[-10:]
                M_train = M_train[-10:]
                mean_buffer = [] # restart stored data
        
        
        
        ### cumulative rewards over time ###
    
        R_prfct_cum[t_idx] = sum(R_prfct)
        R_AdaBoost_cum[t_idx] = sum(R_AdaBoost)
        print(t_idx)
    
    
    ##### compile output #####

    # compile cumulative rewards
    R_cum = {} # initiate dictionary for cumulative reward
    R_cum['perfect'] = R_prfct_cum
    R_cum['AdaBoost'] = R_AdaBoost_cum
    
    # compile acceptance ratio
    acceptance = {} # initiate dictionary for acceptance ratio
    acceptance['perfect'] = ratioAs_prfct
    acceptance['AdaBoost'] = ratioAs_AdaBoost
    acceptance['bias'] = {}
    acceptance['bias']['AdaBoost'] = ratio2A_AdaBoost
    
    # compile default probability
    default = {} # initiate dictionary for default probability
    default['perfect']= default_prob_prfct
    default['AdaBoost'] = default_prob_AdaBoost
    
    # compile parameters
    parameters = {} # initiate dictionary for parameters
    parameters['AdaBoost'] = loan_mdl_AdaBoost # method parameters
    
    # compile decision history
    decision = {}
    decision['actual'] = A_hist_prfct
    decision['AdaBoost'] = A_hist_AdaBoost
    
    
    
    ##### return results #####
    
    return (R_cum,acceptance,default,parameters,decision)



