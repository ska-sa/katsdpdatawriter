#!groovy

@Library('katsdpjenkins@install_pinned_ng') _

katsdp.killOldJobs()
katsdp.setDependencies(['ska-sa/katsdpdockerbase/install_pinned_ng',
                        'ska-sa/katdal/master',
                        'ska-sa/katsdpservices/master',
                        'ska-sa/katsdptelstate/master'])
katsdp.standardBuild(push_external: true,
                     katsdpdockerbase_ref: 'refs/heads/install_pinned_ng')
katsdp.mail('sdpdev+katsdpdatawriter@ska.ac.za')
