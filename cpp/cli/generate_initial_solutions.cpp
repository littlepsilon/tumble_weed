#include "solver_types.hpp"
#include "seed_walk.hpp"
using namespace tumbleweed;

// Internal worker protocol. Only consume compact JSON produced by run.py after replay.
int main(int argc,char** argv) {
    if(argc!=10 && argc!=11) { cerr<<"Use python3 run.py --help\n"; return 2; }
    auto puzzles=read_puzzles_csv(argv[1]);
    vector<Job> jobs;
    ifstream data(argv[2]);
    int threads=stoi(argv[3]), cold=stoi(argv[4]), rounds=stoi(argv[5]);
    u64 root=stoull(argv[6]);
    int width=stoi(argv[7]), slack=stoi(argv[8]);
    int hot_rounds=(argc==11)?stoi(argv[10]):0;
    if(!data || puzzles.empty()) return 2;
    for(auto& p:puzzles) {
        Job job;
        job.p=p;
        int n=-1;
        data>>n;
        if(n<0 || n>1024) return 2;
        for(int i=0;i<n;i++){
            string cell;
            if(!(data>>cell)) return 2;
            Program seed=parse_program_json(cell);
            if(serialize_program_json(seed)!=cell || !verify_program(p,seed)) return 2;
            job.seeds.push_back(move(seed));
        }
        jobs.push_back(move(job));
    }
    #pragma omp parallel for schedule(dynamic,1) num_threads(threads)
    for(int i=0;i<(int)jobs.size();++i) {
        auto& job=jobs[i]; auto& p=job.p; auto& st=job.st;
        try {
            u64 seed=mix64(root ^ stoull(p.id.substr(7)));
            auto start=Clock::now();
            for(int k=0;k<cold;++k)
                {
                    u64 cs = mix64(seed + k);
                    Dag cd = construct_f1_divmod_dag(p, k, cs, 18);
                    Program pr;
                    if (!cd.empty() && schedule_and_allocate(p, cd, pr, 12, cs) && verify_program(p, pr))
                        job.seeds.push_back(move(pr));
                    else
                        job.seeds.push_back(generate(p, k, cs));
                }
            if(job.seeds.empty()) job.seeds.push_back(binary(p));
            stable_sort(job.seeds.begin(),job.seeds.end(),[](auto& a,auto& b){return a.size()<b.size();});
            job.out=job.seeds.front();
            st.initial=job.out.size();
            auto before=Clock::now();
            st.cold=chrono::duration<double>(before-start).count();
            int restart_saved=0,restart_used=0;
            if(rounds && job.out.size()>p.needed_targets.size()) {
                const int reserve=rounds<48?0:min(rounds/4,shared::setting("ELF_V3_RESTART",24,4096));
                const bool split=shared::setting("ELF_V3_SPLIT",0,1);
                optimize(job,seed,rounds-(split?reserve:0),width,slack,stoi(argv[9])!=0,hot_rounds);
                if(reserve && job.out.size()>p.needed_targets.size()) {
                    // Restart from the verified record, seeding the other replicas
                    // with near-length programs that add different helpers.
                    Job sub; sub.p=p; sub.out=job.out; sub.st.initial=int(job.out.size());
                    sub.seeds.push_back(job.out);
                    unordered_set<u64> cover;
                    for(auto& e:replay_to_recipes(p,job.out)) cover.insert(e.out);
                    vector<Dag> ds;
                    for(auto& pr:job.pool) ds.push_back(replay_to_recipes(p,pr));
                    for(int turn=0;turn<3;++turn) {
                        int chosen=-1,score=0;
                        for(int j=0;j<int(ds.size());++j) {
                            int gap=int(ds[j].size())-int(job.out.size());
                            if(gap>4 || ds[j].empty()) continue;
                            int novelty=0;
                            for(auto& e:ds[j]) novelty+=!cover.count(e.out);
                            int rank=novelty*8/(1+max(0,gap));
                            if(rank>score) {score=rank;chosen=j;}
                        }
                        if(chosen<0) break;
                        sub.seeds.push_back(job.pool[chosen]);
                        for(auto& e:ds[chosen]) cover.insert(e.out);
                    }
                    optimize(sub,mix64(seed^0x7a2517edb135ULL),reserve,width,slack,true,0);
                    restart_used=sub.st.epochs;
                    st.epochs+=sub.st.epochs;
                    st.v3_saved+=sub.st.v3_saved; st.v3_groups+=sub.st.v3_groups;
                    st.v3_shared+=sub.st.v3_shared; st.v3_candidates+=sub.st.v3_candidates;
                    st.six_cuts+=sub.st.six_cuts; st.six_candidates+=sub.st.six_candidates;
                    st.six_saved+=sub.st.six_saved; st.six_neutral+=sub.st.six_neutral;
                    st.records+=sub.st.records; st.probes+=sub.st.probes; st.trials+=sub.st.trials;
                    st.neutral+=sub.st.neutral; st.uphill+=sub.st.uphill; st.mixes+=sub.st.mixes;
                    st.bridges+=sub.st.bridges; st.failures+=sub.st.failures;
                    if(sub.out.size()<job.out.size() && verify_program(p,sub.out)) {
                        restart_saved=int(job.out.size()-sub.out.size());
                        job.out=move(sub.out);
                    }
                    vector<Program> combined{job.out};
                    unordered_set<u64> emitted{signature(replay_to_recipes(p,job.out))};
                    for(size_t k=0;k<max(job.pool.size(),sub.pool.size());++k)
                        for(auto pool:{&sub.pool,&job.pool}) if(k<pool->size() && combined.size()<24) {
                            auto& pr=(*pool)[k];
                            if(pr.size()<=job.out.size()+6 && emitted.insert(signature(replay_to_recipes(p,pr))).second)
                                combined.push_back(move(pr));
                        }
                    job.pool=move(combined);
                }
            }
            if(!verify_program(p,job.out) || (int)job.out.size()>st.initial)
                throw runtime_error("invalid incumbent");
            st.search=chrono::duration<double>(Clock::now()-before).count();
            ostringstream line;
            ostringstream pool_json;
            pool_json<<"[";
            if(job.pool.empty()) job.pool.push_back(job.out);
            for(size_t pi=0;pi<job.pool.size();++pi){
                if(pi) pool_json<<",";
                pool_json<<serialize_program_json(job.pool[pi]);
            }
            pool_json<<"]";
            line<<"{\"id\":\""<<p.id<<"\",\"program\":"<<serialize_program_json(job.out)
                <<",\"programs\":"<<pool_json.str()
                <<",\"initial\":"<<st.initial<<",\"final\":"<<job.out.size()
                <<",\"epochs\":"<<st.epochs<<",\"neutral\":"<<st.neutral
                <<",\"uphill\":"<<st.uphill<<",\"mixes\":"<<st.mixes
                <<",\"probes\":"<<st.probes<<",\"trials\":"<<st.trials
                <<",\"bridges\":"<<st.bridges<<",\"failed_pack\":"<<st.failures
                <<",\"restart_saved\":"<<restart_saved<<",\"restart_used\":"<<restart_used
                <<",\"v3_groups\":"<<st.v3_groups<<",\"v3_shared\":"<<st.v3_shared
                <<",\"v3_candidates\":"<<st.v3_candidates<<",\"v3_saved\":"<<st.v3_saved
                <<",\"six_cuts\":"<<st.six_cuts<<",\"six_candidates\":"<<st.six_candidates
                <<",\"six_saved\":"<<st.six_saved<<",\"six_neutral\":"<<st.six_neutral
                <<",\"records\":"<<st.records<<",\"init_s\":"<<st.cold
                <<",\"search_s\":"<<st.search<<"}";
            #pragma omp critical
            { cout<<line.str()<<endl; }
        } catch(const exception& e) { job.error=e.what(); }
    }
    for(auto& job:jobs) if(!job.error.empty()) {
        cerr<<job.p.id<<" "<<job.error<<endl;
        return 1;
    }
}
