# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local CPU compilation/spies only; NOT safe for compute-only login policies."""
from pathlib import Path
import json,os,shutil,subprocess,tempfile,unittest,math,hashlib,re
ROOT=Path(__file__).resolve().parents[1]


class HostPack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(prefix='m2n-host-pack-cpu-')
        cls.build=Path(cls.tmp.name)
        sdk=os.environ['M2N_TEST_NCCL_INCLUDE']
        (cls.build/'cuda_fp16.h').write_text('#pragma once\n')
        cls.flags=[shutil.which('c++'),'-std=c++17','-O1','-Wall','-Wextra','-Werror',
                   '-I'+str(cls.build),'-I'+str(ROOT/'tests/host_pack/stubs'),'-I'+sdk,
                   '-I'+str(ROOT/'src'),'-I'+str(ROOT/'third_party')]
        cmd=cls.flags+[str(ROOT/'src/pack_host_plan.cc'),str(ROOT/'src/reshard_mesh.cc'),
                       str(ROOT/'tests/host_pack/plan_test.cc'),'-o',str(cls.build/'plan')]
        p=subprocess.run(cmd,capture_output=True,text=True)
        if p.returncode: raise RuntimeError(p.stderr)

        cmd=cls.flags+[str(ROOT/'src/m2n_group.cc'),str(ROOT/'tests/host_pack/group_route_test.cc'),
                       '-o',str(cls.build/'group_route')]
        p=subprocess.run(cmd,capture_output=True,text=True)
        if p.returncode: raise RuntimeError(p.stderr)
        cmd=cls.flags+['-pthread',str(ROOT/'src/pack_staging.cc'),str(ROOT/'tests/host_pack/staging_namespace_test.cc'),
                       '-o',str(cls.build/'staging_namespace')]
        p=subprocess.run(cmd,capture_output=True,text=True)
        if p.returncode: raise RuntimeError(p.stderr)

        cmd=cls.flags+['-pthread',str(ROOT/'src/pack_host_pool.cc'),str(ROOT/'src/pack_host.cc'),
                       str(ROOT/'src/pack_host_plan.cc'),str(ROOT/'src/reshard_mesh.cc'),
                       str(ROOT/'tests/host_pack/pool_test.cc'),'-o',str(cls.build/'pool')]
        p=subprocess.run(cmd,capture_output=True,text=True)
        if p.returncode: raise RuntimeError(p.stderr)
        cmd=cls.flags+[str(ROOT/'src/m2n_config.cc'),str(ROOT/'tests/host_pack/config_test.cc'),
                       '-o',str(cls.build/'config')]
        p=subprocess.run(cmd,capture_output=True,text=True)
        if p.returncode: raise RuntimeError(p.stderr)

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def probe(self,shape,sm,sp,dm,dp,element=2,simulate=True):
        data=dict(shape=shape,src=dict(mesh=sm,placements=sp),dst=dict(mesh=dm,placements=dp),
                  element=element,simulate=simulate)
        p=subprocess.run([str(self.build/'plan')],input=json.dumps(data),text=True,capture_output=True,timeout=30)
        self.assertEqual(p.returncode,0,p.stderr)
        result=json.loads(p.stdout)
        self.assertEqual(result['sent'],result['received'])
        return result

    def test_mesh_axis_orders_replication_and_dtypes(self):
        for element in (1,2,4,8):
            for sm,sp in (([2,2],[-1,0]),([2,2],[0,-1]),([2,2],[0,1]),([2,2],[0,0])):
                for dm,dp in (([2,2],[-1,1]),([2,2],[1,-1]),([2,2],[1,0]),([2,2],[-1,-1])):
                    self.probe([16,16],sm,sp,dm,dp,element)

    def test_both_sides_pack_and_uneven_fallback(self):
        r=self.probe([16,12,12],[1,3],[-1,1],[4,3],[-1,2])
        self.assertTrue(r['allgather']);self.assertGreater(r['send_scratch'],0);self.assertGreater(r['receive_scratch'],0)
        r=self.probe([6,8],[1,2],[-1,0],[4,2],[-1,1])
        self.assertFalse(r['allgather'])
        self.assertLessEqual(r['send_scratch'],6*8*2//2)
        self.probe([16],[2,2],[-1,0],[4,1],[-1,0])
        self.probe([8,12,16],[2,2],[1,2],[2,2],[2,1])

    def test_qwen_geometry_dp1_to_dp16(self):
        for shape,axis in (([128,1536,4096],1),([128,4096,1536],2)):
            for dp in (1,2,4,8,16):
                r=self.probe(shape,[1,16],[-1,0],[dp,8],[-1,axis],simulate=False)
                self.assertEqual(r['sent'],math.prod(shape)*2)
                self.assertEqual(r['receive_scratch'],0)

    def test_backend_and_no_device_transport_references(self):
        src=(ROOT/'src/pack_host.cc').read_text()+(ROOT/'src/pack_host_pool.cc').read_text()
        for name in ('ncclDevCommCreate(', 'ncclCommWindowRegister(', 'ncclCommSplit(', 'ncclAllReduce('):
            self.assertNotIn(name,src)
        group=(ROOT/'src/reshard_user_window.cu').read_text()
        self.assertIn('gReshardPackBackend == RESHARD_PACK_BACKEND_HOST',group)
        init=(ROOT/'src/m2n_init.cc').read_text()
        self.assertLess(init.index('packStagingSynchronize();'),init.index('packHostFinalize();'))
        self.assertLess(init.index('packHostFinalize();'),init.index('packStagingFinalize();'))
        config=(ROOT/'src/m2n_config.cc').read_text()
        self.assertIn('PACK_HOST',config)
        self.assertIn('gReshardPackBackend = RESHARD_PACK_BACKEND_HOST;',config)

    def test_production_pool_cross_parent_lanes_and_mismatched_local_slots(self):
        for lanes in (1,2):
            p=subprocess.run([str(self.build/'pool'),str(lanes)],text=True,capture_output=True,timeout=45)
            self.assertEqual(p.returncode,0,p.stdout+p.stderr)
            self.assertIn('CPU_HOST_PACK_POOL=PASS',p.stdout)

    def test_pool_rejects_partial_hits_and_different_instances(self):
        for fault in ('partial','instance'):
            p=subprocess.run([str(self.build/'pool'),'1',fault],text=True,capture_output=True,timeout=45)
            self.assertEqual(p.returncode,0,p.stdout+p.stderr)
            self.assertIn('CPU_HOST_PACK_POOL_REJECT=PASS',p.stdout)

    def test_production_config_and_unchanged_pipe_aliases(self):
        p=subprocess.run([str(self.build/'config')],text=True,capture_output=True,timeout=30)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('CPU_PACK_PIPE_CONFIG=PASS',p.stdout)

    def test_legacy_device_bodies_unchanged(self):
        source=(ROOT/'src/reshard_user_window.cu').read_text()
        # Baseline: main93c1d83, including its compact PACK kernel arguments.
        # Both function bodies were compared byte-for-byte with that upstream.
        for name,sha in (
            ('ncclResult_t reshardCopyPackNormalized(', 'e3d43326283c7b15d7cd28a164c41c8bdad6759845e2aa95e3ec6a9cce19e725'),
            ('static ncclResult_t reshardCopyPackLsaHput(', '89b1e4e6310c03aac56faa5874cb78245f3f757e72424d54fc0caa3cf3819de9')):
            begin=source.index(name);body=source.index('{',begin);depth=0
            for match in re.finditer(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|[{}]',source[body:]):
                if match[0]=='{': depth+=1
                elif match[0]=='}':
                    depth-=1
                    if depth==0:
                        self.assertEqual(hashlib.sha256(source[begin:body+match.end()].encode()).hexdigest(),sha)
                        break
            else: self.fail('unbalanced device function')

    def test_production_group_preserves_per_entry_window_routing(self):
        p=subprocess.run([str(self.build/'group_route')],text=True,capture_output=True,timeout=30)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('CPU_WINDOW_GROUP_ROUTE=PASS',p.stdout)

    def test_production_staging_keeps_host_unregistered_after_device_use(self):
        p=subprocess.run([str(self.build/'staging_namespace')],text=True,capture_output=True,timeout=30)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('CPU_STAGING_NAMESPACE=PASS',p.stdout)


if __name__=='__main__': unittest.main()
