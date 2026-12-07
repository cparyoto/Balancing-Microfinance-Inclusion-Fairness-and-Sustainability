# general data processing libraries
import numpy as np
import math
from copy import deepcopy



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



########## functions for gradient ascent method ##########

def probability_action(s, phi, eps):

    # calculate exp(Q)
    q = np.nanmean((s * phi) + eps, axis=1); q[q<0] = 0.0
    # exp_q = np.exp(q)
    # exp_minq = np.exp(-q)
    
    # policy pi (L form)
    # L = (2 * exp_q / (1+exp_q)) - 1
    # L = (exp_q / (1+exp_q))
    # L = (exp_q - exp_minq) / (exp_q + exp_minq); L[L<0] = 0
    # L = 1 / (1 + exp_minq)
    L = np.tanh(q)
    
    return L

def update_control(s, phi, eps, alpha, R):

    # calculate exp(Q)
    q = np.nanmean((s * phi) + eps, axis=1); # q[q<0] = 0
    # exp_q = np.exp(q)
    # exp_twoq = np.exp(2*q)
    
    # gradient of the probability function
    # del_L = 2*exp_q / (1+exp_q)**2; del_L[np.isinf(exp_q)] = 0
    # del_L = exp_q / (1+exp_q)**2; del_L[np.isinf(exp_q)] = 0
    # del_L = (4*exp_twoq) / (exp_twoq + 1)**2; # del_L[q<0] = 1e-2*q[q<0]
    del_L = 1 - (np.tanh(q))**2; del_L[q<0] = 0.0
    del_q = np.c_[s, np.ones(s.shape)]
    del_pi = del_L[:,None] * del_q
    
    # gradient of the utilities expectation
    F = np.nanmean(R * del_pi, axis=0)
    
    # update parameters
    z = np.concatenate((phi,eps))
    z = z + alpha*F
    phi = z[0:len(phi)]
    eps = z[len(phi):]

    return phi, eps
    
    
    
########## running simulation ##########

def simulation(case_option, train_lim, loan_data, israndom, isgroup, seed,
               action_rule="labeling_classification"):
    
    if not israndom: # if want to set randomness seed for result reproduction
        np.random.seed(seed)
        
    
    ##### initialization #####
    
    Nt = np.zeros([case_option['t'],1]) # list to store applicants number
    
    # parameters for multi-start optimization
    MS_parameters = {\
                    'nPartcl' : 100, \
                    'nkeep' : 10, \
                    'itr' : 1}
    
    # parameters for gradient ascent optimization
    gradient_parameters_DG = 1

    # picking data for initial training
    frac_p_train = 1
    while (frac_p_train >= 1) or (frac_p_train <= 0):
        s_id = np.random.randint(\
             low = 0, high = len(loan_data['status']), \
             size = [1,case_option['Nlim'][1]*10])
        features = deepcopy(loan_data['features'][s_id,:])[0,:,:]
        amounts = deepcopy(loan_data['amount'][s_id,:])[0,:,:]
        rates = deepcopy(loan_data['rate'][s_id,:])[0,:,:]
        status = deepcopy(loan_data['status'][s_id,:])[0,:,:]
        s_train = np.c_[amounts, rates, features] # combine information
        p_train_reg = np.zeros([case_option['Nlim'][1]*10,1])
        p_train_reg[~(status)] = (-1 + case_option['e']) * amounts[~(status)]
        p_train_reg[status] = \
                        amounts[status] * (rates[status] + case_option['e'])
        p_train_bin = status[:,0].astype(int)
        frac_p_train = sum(p_train_bin)/len(p_train_bin)
    p_train = p_train_bin.astype(bool)
    
    # control parameters
    z_lb = -10; z_ub = 10
    phi_arr = np.random.uniform(\
        z_lb, z_ub, [case_option['ninfo'],MS_parameters['nPartcl']])
    phi_SGA = np.zeros([case_option['t'] + 1,case_option['ninfo']])
    eps_arr = np.random.uniform(\
        z_lb, z_ub, [case_option['ninfo'],MS_parameters['nPartcl']])
    eps_SGA = np.zeros([case_option['t'] + 1,case_option['ninfo']])
    
    # calculate initial probability of action using multistart
    R_SGA_init = -np.inf
    for p_idx in range(MS_parameters['nPartcl']): # iterate particles
        # probability of action given each particle
        L = probability_action(s_train, phi_arr[:,p_idx], eps_arr[:,p_idx])
        # make decision for given initial policy
        decision_varialbe = np.random.uniform(0,1,case_option['Nlim'][1]*10)
        A = (decision_varialbe < L)
        # calculate rewards
        R, _, _ = \
            R_A_def(case_option['Nlim'][1]*10, A[:,None], p_train[:,None], \
                    amounts, rates, case_option['e'], 1)
        R_sum = sum(R)
        if R_sum > R_SGA_init:
            R_SGA_init = deepcopy(R_sum)
            phi_SGA[0,:] = deepcopy(phi_arr[:,p_idx])
            eps_SGA[0,:] = deepcopy(eps_arr[:,p_idx])
    
    
    # initiate average cumulative rewards
    R_prfct_cum = np.zeros([case_option['t'],1])
    R_SGA_cum = np.zeros([case_option['t'],1])
    R_accpt_all_cum = np.zeros([case_option['t'],1])
    
    # initiante acceptance ratio
    numA_prfct = np.zeros([case_option['t'],1])
    numA_SGA = np.zeros([case_option['t'],1])
    ratioAs_prfct = np.zeros([case_option['t'],1])
    ratioAs_SGA = np.zeros([case_option['t'],1])
    
    # initiate default probability
    default_prob_prfct = np.zeros([case_option['t'],1])
    default_num_SGA = np.zeros([case_option['t'],1])
    default_prob_SGA = np.zeros([case_option['t'],1])
    
    # initiate decision history
    A_hist_prfct = []
    A_hist_SGA = []
    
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
        
        # probability of action from SGA
        L_q = probability_action(s, phi_SGA[t_idx,:], eps_SGA[t_idx,:])
        
        # Match the two MFSGA use cases named in the paper. The labeling rule
        # uses the expected-reward threshold; probabilistic classification
        # samples an action using the learned repayment/action probability.
        if action_rule == "probabilistic_classification":
            decision_variable = np.random.uniform(0, 1, N)
            A_SGA = (decision_variable < L_q)
        elif action_rule == "labeling_classification":
            threshold = ((1-case_option['e'])/(1+rates)).flatten()
            A_SGA = (L_q >= threshold)
        else:
            raise ValueError(
                "action_rule must be 'labeling_classification' or "
                "'probabilistic_classification'"
            )

        # store decision history
        A_hist_SGA = np.append(A_hist_SGA, A_SGA)
        
        # get reward, number of acceptance, and number of defaults
        R_SGA, numA_SGA[t_idx], default_num_SGA[t_idx] = \
            R_A_def(N, A_SGA[:,None], status, amounts, rates, \
            case_option['e'], ngroup)
        
        # calculate acceptance probability
        ratioAs_SGA[t_idx] = sum(numA_SGA)/sum_Nt # acceptance ratio

        # calculate default probability
        default_prob_SGA[t_idx] = \
            sum(default_num_SGA)/sum(numA_SGA)
        
        # update control parameters using SGA for future period
        alpha = gradient_parameters_DG * math.sqrt(t_idx+1) # step size
        phi_SGA[t_idx+1,:], eps_SGA[t_idx+1,:] = \
            update_control(s, \
                           phi_SGA[t_idx,:], eps_SGA[t_idx,:], alpha, \
                           R_SGA)
        # if t_idx == 0: # first period
        #     phi_SGA[t_idx,:], eps_SGA[t_idx,:] = \
        #         update_control(s, \
        #                        phi_SGA[t_idx,:], eps_SGA[t_idx,:], alpha, \
        #                        R_SGA)
        # else: # the rest of the periods
        #     phi_SGA[t_idx,:], eps_SGA[t_idx,:] = \
        #         update_control(s, \
        #                phi_SGA[t_idx-1,:], eps_SGA[t_idx-1,:], alpha, \
        #                R_SGA)
            
            
        ### cumulative rewards over time ###
    
        R_prfct_cum[t_idx] = sum(R_prfct)
        R_SGA_cum[t_idx] = sum(R_SGA)
        R_accpt_all_cum[t_idx] = R_prfct_cum[t_idx] + \
            sum(amounts[~status] * (-1 + case_option['e']))
        print(t_idx)
    
    ##### compile output #####

    # compile cumulative rewards
    R_cum = {} # initiate dictionary for cumulative reward
    R_cum['perfect'] = R_prfct_cum
    R_cum['SGA'] = R_SGA_cum
    R_cum['accpt_all'] = R_accpt_all_cum
    
    # compile acceptance ratio
    acceptance = {} # initiate dictionary for acceptance ratio
    acceptance['perfect'] = ratioAs_prfct
    acceptance['SGA'] = ratioAs_SGA
    
    # compile default probability
    default = {} # initiate dictionary for default probability
    default['perfect']= default_prob_prfct
    default['SGA'] = default_prob_SGA
    
    # compile parameters
    parameters = {} # initiate dictionary for parameters
    parameters['SGA'] = {} # SGA method parameters
    parameters['SGA']['phi'] = phi_SGA
    parameters['SGA']['eps'] = eps_SGA
    
    # compile decision history
    decision = {}
    decision['actual'] = A_hist_prfct
    decision['SGA'] = A_hist_SGA
    
    
    
    ##### return results #####
    
    return (R_cum,acceptance,default,parameters,decision)



