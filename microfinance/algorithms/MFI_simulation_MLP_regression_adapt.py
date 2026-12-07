# general data processing libraries
import numpy as np
import math
from copy import deepcopy

# library to build MLP model
from tensorflow import keras

# suppresing warning
import warnings
warnings.filterwarnings('ignore') # suppress overflow warnings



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

    # build MLP model
    hidden_layer_sizes = [25, 50, 25]
    loan_mdl_MLP = keras.Sequential()
    loan_mdl_MLP.add(keras.layers.InputLayer(\
                     input_shape = [case_option['ninfo']]))
    for layer_size in hidden_layer_sizes:
        loan_mdl_MLP.add(keras.layers.Dense(layer_size, \
                    activation = 'relu', \
                    kernel_regularizer = keras.regularizers.l1_l2(\
                          l1=1e-4, l2=1e-3)))
        # loan_mdl_MLP.add(keras.layers.BatchNormalization())
        # loan_mdl_MLP.add(keras.layers.LayerNormalization())
        loan_mdl_MLP.add(keras.layers.Dropout(0))
    loan_mdl_MLP.add(keras.layers.Dense(1, activation = 'tanh'))
    loan_mdl_MLP.compile(\
                optimizer = keras.optimizers.Adam(learning_rate=1e-3), \
                loss = 'mean_squared_error')
    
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
    p_train = np.zeros([case_option['Nlim'][1],1])
    p_train[~(status)] = (-1 + case_option['e']) * amounts[~(status)]
    p_train[status] = amounts[status] * (rates[status] + case_option['e'])
    
    # initiate average cumulative rewards
    R_prfct_cum = np.zeros([case_option['t'],1])
    R_MLP_cum = np.zeros([case_option['t'],1])
    
    # initiante acceptance ratio
    numA_prfct = np.zeros([case_option['t'],1])
    numA_MLP = np.zeros([case_option['t'],1])
    ratioAs_prfct = np.zeros([case_option['t'],1])
    ratioAs_MLP = np.zeros([case_option['t'],1])
    
    # initiate default probability
    default_prob_prfct = np.zeros([case_option['t'],1])
    default_num_MLP = np.zeros([case_option['t'],1])
    default_prob_MLP = np.zeros([case_option['t'],1])
    
    # initiate decision history
    A_hist_prfct = []
    A_hist_MLP = []
    
    # Initialize the online CUSUM processor
    threshold = 0.5
    drift = 0.5
    n_min_check = 10
    mean_buffer = []
    
    # initiate biased acceptance ratios
    ratio2A_MLP = np.zeros([case_option['t'],2])
    
    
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
            ngroup = ((features[:,0] * 4).astype(int))[:,None]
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
    
        # keep amount and rate information
        s = np.c_[amounts, rates, features]
        
        # dealing with empty information inderectly
        for feature_idx in range(case_option['ninfo']):
            s_temp = deepcopy(s[:,feature_idx])
            s_temp[np.isnan(s_temp)] = np.nanmean(s_temp)
            s[:,feature_idx] = deepcopy(s_temp)
        s[np.isnan(s)] = 0
        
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
        
        # train model
        loan_mdl_MLP.fit(s_train, p_train, \
                        epochs = 10, verbose = 0, \
                        batch_size = 32, \
                        validation_split = 0.1)
        
        # decide acceptance limit
        step_size = 1e-3 # 10**(-t_idx)
        if t_idx == 0:
            accpt_lim = 0
        elif t_idx == 1:
            accpt_lim += step_size * R_MLP_cum[t_idx-1]
        else:
            accpt_lim += step_size * \
                (R_MLP_cum[t_idx-1] - R_MLP_cum[t_idx-2])
        
        # making decision
        A_MLP = (loan_mdl_MLP.predict(s) > accpt_lim)
        
        # store decision history
        A_hist_MLP = np.append(A_hist_MLP, A_MLP)
        
        # get reward, number of acceptance, and number of defaults
        R_MLP, numA_MLP[t_idx], default_num_MLP[t_idx] = \
            R_A_def(N, A_MLP, status, amounts, rates, \
            case_option['e'], ngroup)
        
        # calculate acceptance probability
        ratioAs_MLP[t_idx] = sum(numA_MLP)/sum_Nt # acceptance ratio
        
        # get biased acceptance ratios
        A01_MLP = [A_MLP & s01[0][:,None], \
                        A_MLP & s01[1][:,None]]
        ratio2A_MLP[t_idx,:] = (np.sum(A01_MLP, axis=1) / \
                                     np.sum(s01, axis=1)[:,None]).reshape(1,2)

        # calculate default probability
        default_prob_MLP[t_idx] = sum(default_num_MLP) / \
            sum(numA_MLP)
        
        # store data for next interpolation
        s_train = np.append(s_train, \
                                 s[A_MLP[:,0]], axis=0)
        acptd_status = status[A_MLP[:,0]] # status of accepted application
        acptd_amounts = amounts[A_MLP[:,0]] # loan amount of the accepted
        acptd_rates = rates[A_MLP[:,0]] # loan rates of the accepted
        p_to_add = np.zeros([len(acptd_status),1])
        p_to_add[~(acptd_status)] = (-1 + case_option['e']) * \
            acptd_amounts[~(acptd_status)]
        p_to_add[acptd_status] = acptd_amounts[acptd_status] * \
            (acptd_rates[acptd_status] + case_option['e'])
        # penalty for fairness
        match fairness['type']:
            case 2:
                if (ratio2A_MLP[t_idx,0] < fairness['target_ratio']):
                    s010 = s01[0][A_MLP[:,0]]
                    p_to_add[s010] = p_to_add[s010] + \
                        (fairness['factor'] * acptd_amounts[s010])
                if (ratio2A_MLP[t_idx,1] < fairness['target_ratio']):
                    s011 = s01[1][A_MLP[:,0]]
                    p_to_add[s011] = p_to_add[s011] + \
                        (fairness['factor'] * acptd_amounts[s011])
            case 3:
                if not(ratio2A_MLP[t_idx,0] == ratio2A_MLP[t_idx,1]):
                    p_to_add[acptd_status] = p_to_add[acptd_status] - \
                        (fairness['factor'] * acptd_amounts[acptd_status])
        # store data with penalty
        p_train = np.append(p_train, \
                                 p_to_add, axis=0)
        if (len(p_train) > train_lim):
            s_train = s_train[-train_lim:,:]
            p_train = p_train[-train_lim:]
        
        # checking if there is changes
        mean_buffer.append(R_MLP_cum[max(0,t_idx-2)]) # store data
        if len(mean_buffer) > n_min_check: # check when there is enough
            current_mean = np.mean(mean_buffer)
            s_neg = max(0, (current_mean - R_MLP_cum[t_idx-1] - drift))
            if s_neg > threshold: # detect changes
                s_train = s_train[-10:,:]
                p_train = p_train[-10:]
                mean_buffer = [] # restart stored data
        
        
        
        ### cumulative rewards over time ###
    
        R_prfct_cum[t_idx] = sum(R_prfct)
        R_MLP_cum[t_idx] = sum(R_MLP)
        print(t_idx)
    
    
    ##### compile output #####

    # compile cumulative rewards
    R_cum = {} # initiate dictionary for cumulative reward
    R_cum['perfect'] = R_prfct_cum
    R_cum['MLP'] = R_MLP_cum
    
    # compile acceptance ratio
    acceptance = {} # initiate dictionary for acceptance ratio
    acceptance['perfect'] = ratioAs_prfct
    acceptance['MLP'] = ratioAs_MLP
    acceptance['bias'] = {}
    acceptance['bias']['MLP'] = ratio2A_MLP
    
    # compile default probability
    default = {} # initiate dictionary for default probability
    default['perfect']= default_prob_prfct
    default['MLP'] = default_prob_MLP
    
    # compile parameters
    parameters = {} # initiate dictionary for parameters
    parameters['MLP'] = loan_mdl_MLP # method parameters
    
    # compile decision history
    decision = {}
    decision['actual'] = A_hist_prfct
    decision['MLP'] = A_hist_MLP
    
    
    
    ##### return results #####
    
    return (R_cum,acceptance,default,parameters,decision)



