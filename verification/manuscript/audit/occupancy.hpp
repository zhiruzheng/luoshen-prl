/* Included inside the detector's anonymous namespace by instrument_g4.py.
 * All calculations below are experimental diagnostics. */
constexpr unsigned O_NETA=150,O_NPHI=144,O_LAYERS=10;
constexpr int O_LIMIT=O_LAYERS*O_NETA*O_NPHI;
constexpr double O_PI=3.1415926535897932384626433832795;
int seed_cell(int layer,double eta,double phi){
    if(layer<0 || layer>=int(O_LAYERS))throw std::runtime_error("layer label outside tracker");
    if(!std::isfinite(eta)||std::abs(eta)>=3.0)return -1;
    int ie=std::clamp(int((eta+3.)/0.04),0,int(O_NETA)-1);
    int ip=int((phi+O_PI)*O_NPHI/(2*O_PI))%O_NPHI;
    return (layer*O_NETA+ie)*O_NPHI+ip;
}

template<typename T>
void putvec(std::ostream& f, const std::vector<T>& v){
    static_assert(std::is_trivially_copyable<T>::value);
    const uint32_t n=v.size(); f.write(reinterpret_cast<const char*>(&n),sizeof(n));
    if(n)f.write(reinterpret_cast<const char*>(v.data()),sizeof(T)*n);
    if(!f) throw std::runtime_error("write failure");
}
void put_snap(std::ostream& f,const ShowerSnapshot& a){
    if(a.tracks.size()!=a.accepted.size())throw std::runtime_error("track key mismatch");
    putvec(f,a.ecal);putvec(f,a.hcal_vis);putvec(f,a.tracks);putvec(f,a.cells);putvec(f,a.accepted);
}
// Read-only mapped library. A worker only materializes the records in one overlay.
struct MappedLibrary {
    int fd=-1; size_t bytes=0;
    const char *base=nullptr;
    std::vector<size_t> offsets;
    template<typename T> size_t field(size_t off,std::vector<T>* out=nullptr)const{
        uint32_t n;
        if(off+sizeof(n)>bytes)throw std::runtime_error("truncated header");
        std::memcpy(&n,base+off,sizeof(n));off+=sizeof(n);
        if(n>10000000u||off+size_t(n)*sizeof(T)>bytes)throw std::runtime_error("truncated record");
        if(out){out->resize(n);if(n)std::memcpy(out->data(),base+off,sizeof(T)*n);}
        return off+sizeof(T)*n;
    }
    size_t advance(size_t off,ShowerSnapshot* sp=nullptr)const{
        off=field<SparseCell>(off,sp?&sp->ecal:nullptr);
        off=field<SparseCell>(off,sp?&sp->hcal_vis:nullptr);
        off=field<RecoTrack>(off,sp?&sp->tracks:nullptr);
        off=field<int>(off,sp?&sp->cells:nullptr);
        return field<int>(off,sp?&sp->accepted:nullptr);
    }
    void open_read(const std::string& p){
        fd=::open(p.c_str(),O_RDONLY);
        struct stat st{};
        if(fd<0 || fstat(fd,&st)<0 || st.st_size<=0)throw std::runtime_error("missing MB snapshots");
        bytes=st.st_size;
        const auto ptr=mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,0);
        if(ptr==MAP_FAILED)throw std::runtime_error("mapping MB snapshots");
        base=static_cast<const char*>(ptr);
        for(size_t off=0;off<bytes;){offsets.push_back(off);off=advance(off);}
    }
    ShowerSnapshot get(size_t i)const{
        ShowerSnapshot z;advance(offsets.at(i),&z);
        if(z.tracks.size()!=z.accepted.size())throw std::runtime_error("track ID count");
        return z;
    }
    ~MappedLibrary(){if(base)munmap(const_cast<char*>(base),bytes);if(fd>=0)::close(fd);}
};

static inline uint64_t domain(uint64_t root,uint64_t event,uint64_t tag,uint64_t j){
    return splitmix64(root ^ splitmix64((event<<24) ^ (tag<<12) ^ j));
}
static inline double stable_uniform(uint64_t seed,uint64_t slot,uint64_t ix){
    return (splitmix64(seed ^ splitmix64((slot<<32)^ix)) >> 11)*0x1.0p-53;
}
struct CellBuffer{
    std::vector<int> sums=std::vector<int>(O_LIMIT);
    void add(const ShowerSnapshot& s,int rot,int sign){
        for(auto k:s.cells)if(k>=0){
            if(k>=O_LIMIT)throw std::runtime_error("bad seed index");
            sums[shiftPhiIdx(k,O_NPHI,2*rot)]+=sign;
        }
    }
};
struct OccupiedTrack{
    int foreign;
    double u;
};
struct ThinStats{
    int n=0,active=0,removed=0,neigh=0;
    double pT=0,lost_pT=0;
};
using TrackList=std::vector<OccupiedTrack>;
TrackList inspect_hits(CellBuffer& cells,const ShowerSnapshot& snap,int rot,uint64_t seed,size_t slot){
    TrackList list;list.reserve(snap.tracks.size());
    if(snap.accepted.size()!=snap.tracks.size())throw std::runtime_error("marker alignment");
    cells.add(snap,rot,-1);
    for(size_t i=0;i<snap.tracks.size();i++){
        const int key=snap.accepted[i];
        const int n=key<0?0:cells.sums.at(shiftPhiIdx(key,O_NPHI,rot*2));
        if(n<0)throw std::runtime_error("negative occupancy");
        list.push_back({n,stable_uniform(seed,slot,i)});
    }
    cells.add(snap,rot,1);
    return list;
}
ShowerSnapshot thin_tracks(const ShowerSnapshot& src,const TrackList& collisions,double rate,ThinStats& st){
    ShowerSnapshot out;out.ecal=src.ecal;out.hcal_vis=src.hcal_vis;
    for(size_t i=0;i<src.tracks.size();i++){
        auto &k=collisions.at(i);const auto& t=src.tracks[i];
        const double pt=std::hypot(t.px,t.py);
        st.n++;st.pT+=pt;st.active+=(k.foreign>0);st.neigh+=k.foreign;
        bool loss=k.foreign>0&&rate>0&&(rate==1.0||k.u<1-std::pow(1.-rate,k.foreign));
        if(loss){++st.removed;st.lost_pT+=pt;}
        else out.tracks.push_back(t);
    }
    return out;
}
void print_stats(std::ostream& os,const ThinStats& s){
    os<<'\t'<<s.n<<'\t'<<s.active<<'\t'<<s.neigh<<'\t'<<s.removed<<'\t'<<s.pT<<'\t'<<s.lost_pT;
}
void print_stats_keys(std::ostream& os,const std::string& s){
    for(auto k:{"n","colliding","neighbors","loss","pt","lost_pt"})os<<'\t'<<s<<'_'<<k;
}
bool same_jet(const Jet6D& a,const Jet6D& b){
    return a.has_jet==b.has_jet&&a.mass==b.mass&&a.pt==b.pt&&a.msd==b.msd&&a.tau21==b.tau21&&a.nconst==b.nconst&&a.abseta==b.abseta;
}
struct ViewStudy{
    bool extra_overlay=false;
    MappedLibrary lib;
    std::ofstream jet,draw;
    CellBuffer hits;
    int checked=0;
    void open(const std::string& path,const std::string& output){
        lib.open_read(path);
        jet.open(output+".views");
        jet<<"event\tmu\tshower\toverlay\tmodel\tactual_mu\tview_seed\tocc_seed\ttrack_seed\tword1\tword2";
        print_stats_keys(jet,"hs");print_stats_keys(jet,"pu");
        jet<<'\t';writeJet6DHeader(jet,"calo");jet<<'\t';writeJet6DHeader(jet,"pf");
        jet<<"\treco_s\tcalo_checked\n"<<std::setprecision(10);
        draw.open(output+".draws",std::ios::binary);
        if(!draw||!jet)throw std::runtime_error("output open error");
    }
    void remember(int i,int mu,int b,const PileupOverlay& ov){
        std::vector<uint32_t> w{uint32_t(i),uint32_t(mu),uint32_t(b)};
        for(auto [idx,rot]:ov.draws){
            if(idx>=1u<<24||rot<0||rot>=72)throw std::runtime_error("draw overflow");
            w.push_back((uint32_t(idx)<<8)|uint32_t(rot));
        }
        putvec(draw,w);
    }
    void assess(const ShowerSnapshot& hard,const PileupOverlay& ov,uint64_t ovkey,uint64_t losskey,
                int event,int mu,int j,int k,uint64_t root,double C,bool pilot,bool check){
        auto start=std::chrono::steady_clock::now();
        std::vector<ShowerSnapshot> pu;
        pu.reserve(ov.draws.size());
        PileupOverlay map;
        hits.add(hard,0,1);
        for(auto [idx,rot]:ov.draws){
            pu.emplace_back(lib.get(idx));
            hits.add(pu.back(),rot,1);map.draws.emplace_back(pu.size()-1,rot);
        }
        auto hot=inspect_hits(hits,hard,0,losskey,0);
        std::vector<TrackList> cold; cold.reserve(pu.size());
        for(size_t l=0;l<pu.size();l++)
            cold.emplace_back(inspect_hits(hits,pu[l],map.draws[l].second,losskey,l+1));
        hits.add(hard,0,-1);
        for(size_t l=0;l<pu.size();l++)hits.add(pu[l],map.draws[l].second,-1);
        if(check&&*std::max_element(hits.sums.begin(),hits.sums.end())!=0)throw std::runtime_error("cell buffer residue");
        uint64_t n=2*event+j;
        uint64_t h1=splitmix64(root^splitmix64(n)),h2=splitmix64(h1^0x243f6a8885a308d3ULL);
        uint64_t trseed=domain(root,event,0x41,j);
        Jet6D original,originalPF;
        int prevH=0,prevP=0;
        // 0 original, 1 moderate joint, 2 all colliding joint, 3 common scale only,
        // 4 hard only, 5 overlaid minimum bias only.
        for(int m=0;m<(pilot?6:4);m++){
            double c_hs=(m==2)?1:(m==1||m==4)?.25:0;
            double c_pu=(m==2)?1:(m==1||m==5)?.25:0;
            double scale=m==3?C:130.0475;
            ThinStats hh,pp;
            auto hs=thin_tracks(hard,hot,c_hs,hh);
            std::vector<MinBiasRecord> mb;mb.reserve(pu.size());
            for(size_t l=0;l<pu.size();l++)
                mb.emplace_back(buildMinBiasRecord(thin_tracks(pu[l],cold[l],c_pu,pp),scale));
            if(m==2&&(hh.removed<prevH||pp.removed<prevP||hh.active!=hh.removed||pp.active!=pp.removed))
                throw std::runtime_error("non-nested losses");
            if(m==1){prevH=hh.removed;prevP=pp.removed;}
            Jet6D calo,pf;
            bool calc=(m==0||check||mu==0);
            reconstructFromSnapshot(hs,mb,map,C,1.,mu>0,calo,pf,!calc);
            if(!calc)calo=original;
            else if(m==0){original=calo;originalPF=pf;}
            else{
                if(!same_jet(calo,original))throw std::runtime_error("calo invariant");
                if((mu==0||((!hh.removed&&!pp.removed)&&m!=3))&&!same_jet(pf,originalPF))throw std::runtime_error("deterministic PF invariant");
                checked++;
            }
            if(mu==0&&(hh.removed||pp.removed||hh.active||pp.n))throw std::runtime_error("unexpected mu=0 occupancy");
            auto end=std::chrono::steady_clock::now();
            jet<<event<<'\t'<<mu<<'\t'<<j<<'\t'<<k<<'\t'<<m<<'\t'<<pu.size()<<'\t'<<ovkey<<'\t'<<losskey<<'\t'<<trseed
               <<'\t'<<((h1&0x7fffffffULL)+1)<<'\t'<<((h2&0x7fffffffULL)+1);
            print_stats(jet,hh);print_stats(jet,pp);
            jet<<'\t';writeJet6D(jet,calo);jet<<'\t';writeJet6D(jet,pf);
            jet<<'\t'<<std::chrono::duration<double>(end-start).count()<<'\t'<<int(calc)<<'\n';
            if(!jet)throw std::runtime_error("write error");
            start=std::chrono::steady_clock::now();
        }
    }
    void observe(int i,uint64_t root,double C,const ShowerSnapshot& a,const ShowerSnapshot& b,bool pair,bool pilot,bool check,bool extended){
        // Only the pilot needs S2,B1 for a full 2 x 2 variance decomposition.
        for(int mu:{0,40,140,200}){
            if(mu!=200&&!extended)continue;
            for(int k=1;k<=(((pair||extra_overlay)&&mu>0)?2:1);k++){
                uint64_t p=domain(root,i,0x50+mu,k),s=domain(root,i,0x180+mu,k);
                std::mt19937_64 rng(p);
                auto ov=samplePileupOverlay(double(mu),lib.offsets.size(),rng);
                remember(i,mu,k,ov);
                assess(a,ov,p,s,i,mu,1,k,root,C,pilot,check);
                if(pair&&(pilot||k==2||mu==0))assess(b,ov,p,s,i,mu,2,k,root,C,pilot,check);
            }
        }
    }
};
