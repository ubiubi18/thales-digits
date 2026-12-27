// Final-state-only deployment. The inference and inverse entry points share
// model parameters but receive no pointers into the encoder's input or scratch.
#include <arm_neon.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include <cstdio>
using B=uint8_t;
using I=int8_t;

static int dot8(const I* x,const I* w,int m) {
    int32x4_t a={},b={},c={},d={};
    int j=0;
    for (; j+64<=m;j+=64) {
        a=vdotq_s32(a,vld1q_s8(x+j),vld1q_s8(w+j));
        b=vdotq_s32(b,vld1q_s8(x+j+16),vld1q_s8(w+j+16));
        c=vdotq_s32(c,vld1q_s8(x+j+32),vld1q_s8(w+j+32));
        d=vdotq_s32(d,vld1q_s8(x+j+48),vld1q_s8(w+j+48));
    }
    for (;j+16<=m;j+=16) a=vdotq_s32(a,vld1q_s8(x+j),vld1q_s8(w+j));
    int sum=vaddvq_s32((a+b)+(c+d));
    for (;j<m;++j) sum+=int(x[j])*int(w[j]);
    return sum;
}

struct Header {
    char magic[4];
    B channels,depth,mix,threshold;
    uint16_t positions,classes;
    B mlp,reserved[19];
};
static_assert(sizeof(Header)==32);
static int32_t i32(const B* x) {
    int32_t a;
    std::memcpy(&a,x,4);
    return a;
}

struct Model {
    Header h;
    const I *book,*bits;
    const B *start,*head;
    int width,row;
    int offset(int layer) const {
        return layer*8+(6*layer+std::min(layer,4))*row;
    }
    Model(const B* data) {
        std::memcpy(&h,data,sizeof(h));
        width=196*h.channels;
        row=width+8+256;
        book=reinterpret_cast<const I*>(data+sizeof(h));
        bits=book+16*h.channels;
        start=reinterpret_cast<const B*>(bits+64);
        head=start+offset(h.depth);
    }

    template<int K> void update(B* tiles,I* x,int tile) const {
        std::memcpy(x+tile*K,book+tiles[tile]*K,K);
    }
    template<int K> void expand(const B* src,B* tiles,I* x) const {
        for(int i=0;i<98;++i) {
            tiles[2*i]=src[i]&15;
            tiles[2*i+1]=src[i]>>4;
            update<K>(tiles,x,2*i);
            update<K>(tiles,x,2*i+1);
        }
    }
    static void pack(const B* tiles,B* dst) {
        for(int i=0;i<98;++i) dst[i]=B(tiles[2*i]|(tiles[2*i+1]<<4));
    }
    static void regroup(B* tiles,const B* ids,int count) {
        for(int j=0;j+1<count;j+=2) {
            int a=ids[j],b=ids[j+1];
            B mask=(tiles[a]^tiles[b])&12;
            tiles[a]^=mask;
            tiles[b]^=mask;
        }
    }
    template<int K> void cross(B* tiles,I* x,int l,const B* ids) const {
        const B* prior=start+offset(l-1);
        int a=prior[l<=4?6:5],b=ids[0];
        B mask=(tiles[a]^tiles[b])&12;
        tiles[a]^=mask;
        tiles[b]^=mask;
        update<K>(tiles,x,a);
        update<K>(tiles,x,b);
    }

    template<int K> void layers(B* tiles,I* x,bool reverse) const {
        for(int t=0;t<h.depth;++t) {
            int l=reverse?h.depth-1-t:t;
            const B *ids=start+offset(l);
            const B *r=ids+8;
            const int count=l<4?7:6;
            // Each target column of the controller matrix is exactly zero.
            // Thus both directions obtain identical bins before any update.
            if(h.mix==1&&!reverse) regroup(tiles,ids,count);
            if(h.mix==2&&l&&!reverse) cross<K>(tiles,x,l,ids);
            for(int j=0;j<count;++j,r+=row) {
                int s=dot8(x,reinterpret_cast<const I*>(r),196*K);
                int64_t z=int64_t(s)*i32(r+width)+i32(r+width+4);
                int bin=int(std::clamp<int64_t>((z+(1<<19))>>20,0,15));
                B& v=tiles[ids[j]];
                B entry=r[width+8+bin*16+v];
                v=reverse?entry>>4:entry&15;
            }
            if(h.mix==1&&reverse) regroup(tiles,ids,count);
            if(h.mix==2&&l&&reverse) cross<K>(tiles,x,l,ids);
            for(int j=0;j<count;++j) update<K>(tiles,x,ids[j]);
        }
    }
    B classify(const B *src,I* x) const {
        for(int j=0;j<98;++j) {
            std::memcpy(x+8*j,bits+(src[j]&15)*4,4);
            std::memcpy(x+8*j+4,bits+(src[j]>>4)*4,4);
        }
        const B* rows=head;
        int n=784;
        if(h.mlp) {
            // Reuse the tile scratch. The inverse reloads it from the serialized state.
            I* hidden=x-196;
            for(int j=0;j<192;++j) {
                auto r=head+j*792;
                auto z=int64_t(dot8(x,reinterpret_cast<const I*>(r),784))*i32(r+784)+i32(r+788);
                hidden[j]=I(std::clamp<int64_t>((z+(1<<19))>>20,0,255)-128);
            }
            rows+=192*792;
            x=hidden;
            n=192;
        }
        int64_t best=std::numeric_limits<int64_t>::min();
        B label=0;
        for(int j=0;j<10;++j) {
            auto r=rows+j*(n+8);
            int64_t z=int64_t(dot8(x,reinterpret_cast<const I*>(r),n))*i32(r+n)+i32(r+n+4);
            if(z>best){best=z;label=B(j);}
        }
        return label;
    }

    template<int K> void run(int op,int n,const B* src,B* state,B* cls,B* restored,B* work) const {
        B* tiles=work;
        auto x=reinterpret_cast<I*>(work+196);
        for(int i=0;i<n;++i) {
            if(op==0||op==4) {
                expand<K>(src+i*98,tiles,x);
                layers<K>(tiles,x,false);
                pack(tiles,state+98*i);
                if(op==0) continue;
            }
            if(op!=2) cls[i]=classify(state+98*i,x);
            if(op!=1) {
                expand<K>(state+98*i,tiles,x);
                layers<K>(tiles,x,true);
                pack(tiles,restored+98*i);
            }
        }
    }
};

extern "C" int check(const B* data,size_t n) {
    Header h;
    if(n<sizeof(h)) return 0;
    std::memcpy(&h,data,sizeof(h));
    if(std::memcmp(h.magic,"TV02",4)||h.positions!=196||h.classes!=10||
       (h.channels!=2&&h.channels!=4)||h.depth>32||h.mix>2||h.mlp>1) return 0;
    size_t size=32+16*h.channels+64+8*h.depth+
        (6*h.depth+std::min(4,int(h.depth)))*(196*h.channels+8+256)+(h.mlp?192*792+2000:7920);
    if(size!=n) return 0;
    Model m(data);
    for(int l=0;l<h.depth;++l) {
        const B* ids=m.start+m.offset(l);
        for(int j=0;j<(l<4?7:6);++j) if(ids[j]>=196) return 0;
    }
    return 1;
}

// 0 encoder, 1 readout, 2 inverse, 3 reader, 4 joint timing.
extern "C" void apply_v2(const B* data,int op,int n,const B* src,B* state,
                           B* cls,B* restored,B* work) {
    Model m(data);
    if(m.h.channels==2) m.run<2>(op,n,src,state,cls,restored,work);
    else m.run<4>(op,n,src,state,cls,restored,work);
}

#ifdef STANDALONE
int main(int argc,char** argv) {
    if(argc!=2) return 1;
    auto fp=std::fopen(argv[1],"rb");
    if(!fp) return 2;
    std::fseek(fp,0,SEEK_END);
    long size=std::ftell(fp);
    if(size<32||size>400000) return 3;
    std::rewind(fp);
    std::vector<B> file(size);
    if(std::fread(file.data(),1,size,fp)!=size_t(size)) return 4;
    std::fclose(fp);
    if(!check(file.data(),size)) return 5;
    B state[98],result[99],work[980];
    while(true) {
        size_t read=std::fread(state,1,98,stdin);
        if(!read) break;
        if(read!=98) return 6;
        std::memset(work,0x55,sizeof(work));
        apply_v2(file.data(),3,1,nullptr,state,result,result+1,work);
        if(std::fwrite(result,1,99,stdout)!=99) return 7;
    }
    return std::ferror(stdin)||std::ferror(stdout);
}
#endif
