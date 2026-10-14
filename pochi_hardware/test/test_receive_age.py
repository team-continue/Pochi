from pathlib import Path
import subprocess

def test_receive_interrupt_timestamp_race_rollover_and_real_stale_age(tmp_path):
    header=Path(__file__).resolve().parents[1]/'firmware/teensy41_test/src'
    source=tmp_path/'receive_age_test.cc'
    source.write_text(r"""
    #include <cassert>
    #include <cstdint>
    #include "receive_age.h"
    int main() {
      int calls=0;
      auto clock=[&calls](){++calls;return uint32_t(100020);};
      // Normal fresh/stale samples keep the cheap, supplied clock snapshot.
      assert(pochi::elapsed_receive_us(100000,99900,clock)==100);
      assert(pochi::elapsed_receive_us(900000,500000,clock)==400000);
      assert(calls==0);
      // ISR arrives AFTER old now was sampled: this used to be 0xfffffff6.
      assert(pochi::elapsed_receive_us(100000,100010,clock)==10);
      assert(calls==1);
      // A receive right across the 32-bit timer wrap is still fresh.
      assert(pochi::elapsed_receive_us(25,0xfffffff0u,clock)==41);
      assert(pochi::elapsed_receive_us(0xfffffff0u,10u,[](){return uint32_t(30);})==20);
      // Do not turn a genuinely very old timestamp into zero/fresh.
      assert(pochi::elapsed_receive_us(0x90000000u,0u,[](){return uint32_t(0x90000010u);})==0x90000010u);
      // Force many small ISR-after-clock races, including near the wrap.
      for (uint32_t now : {10000u,0xfffffff0u}) {
        for(uint32_t dt=1;dt<500;++dt) {
          const uint32_t received=now+dt;
          const uint32_t current=received+7;
          assert(pochi::elapsed_receive_us(now,received,[current](){return current;})==7);
        }
      }
    }
    """)
    executable=tmp_path/'receive_age_test'
    subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','-include','initializer_list',
                    '-I',str(header),str(source),'-o',str(executable)],check=True)
    subprocess.run([str(executable)],check=True)
