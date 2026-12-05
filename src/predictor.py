from graph_tool import Graph
from graph_tool import centrality
from graph_tool import clustering
from graph_tool import topology
from sklearn import linear_model
import numpy
import graph_loader

def compute_features(graph):
    featured_graph = graph.copy()

    featured_graph.vp["betweenness"] = centrality.betweenness(featured_graph)[0] #1st is vertex, 2nd is edges

    featured_graph.vp["closeness"] = centrality.closeness(featured_graph)

    featured_graph.vp["pagerank"] = centrality.pagerank(featured_graph)

    #if we work with weighted matrix we could use katz centrality

    featured_graph.vp["cluster_coef"] = clustering.local_clustering(featured_graph)

    featured_graph.vp["degree"] = featured_graph.degree_property_map("total")

    featured_graph.vp["perc_degree"] = featured_graph.new_vertex_property("double")
    if featured_graph.num_vertices()>1: #edge case: graph is 1 single vertex or empty
        featured_graph.vp["perc_degree"].a = featured_graph.vp.degree.a / featured_graph.num_vertices()-1
    else:
        featured_graph.vp["perc_degree"].set_value(1)
        
    return featured_graph

def locate_motif(graph,motif,motif_name="default"):
    featured_graph = graph.copy()
    featured_graph.vp.clear()   #removes other vertex property map to keep only vertex membership for given motif

    motifs_found, _, maps = clustering.motifs(featured_graph, motif.num_vertices(),motif_list=[motif],return_maps=True)
    #1st list of motifs=subgraphs, 2nd number of motifs in whole graph,
    #3rd list that for each motif given in input (here 1) contains a list for every "subgraph" found, this inner list is a "list" of nodes
    featured_graph.vp[motif_name] = featured_graph.new_vertex_property("int") #probably easier to use in predictor
    featured_graph.vp[motif_name].set_value(0)
    for map in maps[0]: # maps[0] beacuse there is only 1 motif to look
        for vertex in map.a:
            featured_graph.vp[motif_name][vertex] = 1

    return featured_graph

def featureToMatrix(graph):
    features=[]
    for feature in graph.vp.keys():
        features.append(graph.vp[feature].a)
    return numpy.column_stack(features)

def featureToLabel(graph,motif,motif_name="default"):
    labeled_graph = locate_motif(graph,motif,motif_name)        
    return labeled_graph.vp[motif_name].a


def single_training (X,Y,predictor=None,random_samples_perc=1):
    if predictor is None:  # if previous predictor is not given it creates one
        predictor = linear_model.LogisticRegression(warm_start=True) #it doesn't reset after each training=fit
    if random_samples_perc<1:   #if == 1 means all nodes are used, otherwise only a percentage of them
        indexes = numpy.random.choice(len(X), size = int(len(X)*random_samples_perc))    #with replace=False we can avoid picking the same sample more than once
        X=X[indexes]
        Y=Y[indexes]
    return predictor.fit(X,Y)

def allG_train(graphs, size):
    #compute training data
    features = [] # vector containging matrixes of features for each graph
    trueLabels = [] # vector containg, for each motif the true label in every graph
    motifs=generate_motifs(size)
    print("motifs done")
    tot_vertices=0
    for g in graphs:
        features.append(featureToMatrix(compute_features(g)))
        tot_vertices+=g.num_vertices()
        tmp = []
        for m in motifs:
            tmp.append(featureToLabel(g,m))
            print("doing true labels")
        trueLabels.append(tmp)

    print("data gathered,training incoming")
    #training part
    #also this should become parallel in future
    models=[]   #one model per motif
    for i,m in enumerate(motifs):
        #if we use a more advanced ml approach there should be an initialization of the "global" model here
        ml = linear_model.LogisticRegression(warm_start=True)   #warm start for LATER online learning
        ml.fit(numpy.zeros((2,features[0].shape[1])),numpy.array([0,1])) #initialize model
        ml.coef_.fill(0)
        ml.intercept_.fill(0)
        # change all parameters to 0 => model is "empty"
        for j,g in enumerate(graphs):
            print(features[j])
            print(trueLabels[i][j])
            fed_ml = single_training(features[j],trueLabels[j][i])  #could be included a percentage sampling
            ml.coef_ += fed_ml.coef_* (g.num_vertices()/tot_vertices)
            ml.intercept_ += fed_ml.intercept_* (g.num_vertices()/tot_vertices)
        models.append(ml)
    return models

def getScore(graph,motif,motif_name,predictor):
    X = featureToMatrix(compute_features(graph))
    Y = featureToLabel(graph,motif,motif_name)
    return predictor.score(X,Y)

def predict(graph,predictor):
    X = featureToMatrix(compute_features(graph))
    pred = predictor.predict_proba(X)
    result = []
    for elem in pred:   #predict_proba gives 2 values: prob_class=0 , prob_class=1; so keep 2nd element (1st is 1-it)
        result.append(elem[1].round(5))  #rounding factor to avoid tens of decimals, can be easily changed
    return result

def generate_motifs(size):      #probably exist a better way to generate all of them
    if size >= 7: raise ValueError("size limited up to 6 nodes for computing all possible graphlets")
    #6 takes quite a bit of time but it's doable
    motifs=[]
    edges=[]
    for i in range(size):
        for j in range(i+1,size):
            edges.append((i,j))
    n=len(edges)
    for i in range(2**n):
        bin_i = format(i, f'0{n}b') #treat i as a binary number
        if bin_i.count('1')>=size-1: #size-1 necessary condition for the graph to be connected (not sufficent)
            g = Graph(directed=False)
            g.add_vertex(size)
            for j in range(n):
                if bin_i[j] == '1':
                    g.add_edge(*edges[j])
            if len(topology.label_components(g)[1]) == 1:
                isomorph=False
                for h in motifs:
                    if topology.isomorphism(g,h):
                        isomorph=True
                        break
                if not isomorph:
                    motifs.append(g)
    return motifs

#testing lines

train_graphs=[]
train_graphs.append(graph_loader.load_mtx("../data/bio-celegans/bio-celegans.mtx", directed=False))
train_graphs.append(graph_loader.load_mtx("../data/bio-yeast/bio-yeast.mtx", directed=False))
models=allG_train(train_graphs,4)

"""for i in range(1,7):
    print("size"+str(len(generate_motifs(i))))
"""

"""g=graph_loader.load_mtx("../data/bio-celegans/bio-celegans.mtx", directed=False)
g_test = graph_loader.load_mtx("../data/bio-yeast/bio-yeast.mtx", directed=False)
test_motif = Graph(directed=False)
test_motif.add_vertex(4)
test_motif.add_edge_list([(0,1),(0,2),(1,3),(2,3)])

t_features = featureToMatrix(compute_features(g))                
t_labels = featureToLabel(g,test_motif,"square")

ml=training(t_features,t_labels,random_samples_perc=0.4)
for i in range(0,3):
    ml=training(t_features,t_labels,predictor=ml,random_samples_perc=0.4)
print(predict(g_test,ml))
print(getScore(g_test,test_motif,"square",ml))
print(ml.coef_)"""